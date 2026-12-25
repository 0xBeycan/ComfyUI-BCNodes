"""Face Detailer: SAM 3 finds every face of a frame; the character's face is detailed with the main
model (the one with the character LoRA), every other face with `model_no_lora` when it is connected and
not at all when it is not. Each face gets two passes of the detailer core (core.py): the face, then its
eyes as one region (the union of SAM 3's eye detections on the face's box of the frame the face pass
left, cut to the face's mask), so the model sees both eyes in one crop and their gazes match; one eye
alone when only one is found.

- The character: the face the external mask overlaps most (none when it overlaps none); without the
  mask, the face of the largest area. Chosen among every face found, before the size gate.
- The size gate: a face shorter than MIN_FACE_HEIGHT px is left as it is (its eyes are a few pixels); a
  face taller than `max_height` px skips the face pass. Every pass samples its region by one rule, core's:
  the region's longer side at s.size px inside a crop sampled at s.crop_size px; a region whose longer
  side is s.size px or more skips its pass (core.locate). The face pass with the face's settings, the eye
  pass with the eyes' (their own size, crop size and denoise). So a face too large for the face pass keeps
  its own pixels while its eyes are still detailed.
- Order: the character first, with its model, then the other faces with theirs, so the model changes
  once per frame.
- A pass at denoise 0 is off, as its toggle off: it would redraw nothing, so its regions keep their pixels and
  are not marked (the eye pass off: no eye search).
- Face and eyes both off: the image passes through as it is and SAM 3 is not loaded.
- Reuse (run's last_faces, last_first_pass): the faces found and each frame's first face pass are kept by the node and
  reused while what decides them is unchanged, so a sampling setting does not run SAM 3 again and an eye setting
  samples no first face again.
- One console line per run: the faces found, the passes run, what was left as it is and why, the frames
  without a face or whose mask overlaps none; a warning when no pass ran or the mask overlaps no face (the
  character's face is then not detailed with `model`).

SAM 3 is the multiplex checkpoint under models/checkpoints (models/sam3, downloaded on first use when
missing); its prompts are fixed here. Everything beyond torch is imported on first use.
"""

import logging
from collections import Counter

import torch

from ...libs.image import output_dtype
from ...libs.lora_keys import first_names
from ...libs.mask import fit_mask_frame
from ...models.sam3.detect import detect, text_condition
from ...models.sam3.loader import load
from .core import detail, differential, locate, mark, working_frame
from .region import bounds

FACE_PROMPT = "face:200"  # every face: ":N" keeps up to N detections; SAM 3's detector has 200 queries
EYES_PROMPT = "eyes:2"    # each eye a detection; the two detailed as one region
MIN_FACE_HEIGHT = 64      # px: a shorter face gets no pass (an eye about 13 px; the model would invent the face)


def find_faces(sam, cond, frame, threshold):
    """The faces SAM 3 finds on `frame` (H, W, C): their masks (H, W bool), the empty ones left out."""
    masks, _ = detect(sam, cond, frame[None], threshold, individual_masks=True)
    return [m for m in (mask > 0.5 for mask in masks) if bool(m.any())]


def character(faces, select):
    """The index in `faces` (H, W bool masks) of the character's face: the face `select` (H, W bool)
    overlaps most, None when it overlaps none; `select` None: the face of the largest area. None when
    there is no face."""
    if not faces:
        return None
    if select is None:
        areas = [int(face.sum()) for face in faces]
        return areas.index(max(areas))
    overlaps = [int((face & select).sum()) for face in faces]
    return overlaps.index(max(overlaps)) if max(overlaps) > 0 else None


def find_part(sam, cond, frame, face, threshold):
    """The region SAM 3 finds for `cond` on the box of `face` (H, W bool) of `frame`: the union of its
    detections, cut to the face's mask; None when none of it is inside the face."""
    x0, y0, x1, y1 = bounds(face)
    masks, _ = detect(sam, cond, frame[None, y0:y1, x0:x1], threshold, individual_masks=True)
    part = torch.zeros_like(face)
    part[y0:y1, x0:x1] = (masks > 0.5).any(dim=0)
    part &= face
    return part if bool(part.any()) else None


def _detail(frame, region, model, sampler, s, changed):
    """One pass of the core on `region` (H, W bool) of `frame` (`model` the model connected, `sampler` its
    Differential Diffusion clone), its pixels marked in `changed`; nothing when its longer side is s.size px
    or more. Whether it ran."""
    located = locate(region, s)
    if located is not None:
        detail(frame, located, model, sampler, s)
        mark(changed, located)
    return located is not None


def _face_step(frame, face, connected, sampler, s, changed, face_pass, max_height, height):
    """The face pass of one face of `height` px on `frame` (marked in `changed`) -> (passes, left): the Counters of
    the run's console line it adds to."""
    passes, left = Counter(), Counter()
    if face_pass and height > max_height:
        left[f"face passes over max_face_height {max_height} px"] += 1
    elif face_pass:
        ran = _detail(frame, face, connected, sampler, s, changed)
        passes["face"] += ran
        left[f"face passes at face_size {s.size} px or more"] += not ran
    return passes, left


def run(image, model, model_no_lora, face_s, eye_s, sam3_model, threshold, select, max_height, face_pass, eyes_pass,
        last_faces=None, last_first_pass=None):
    """BC_FaceDetailer: (image with the faces detailed, the pixels changed), frame by frame into outputs of
    the image's dtype when that is half precision, float32 otherwise. `select`: the optional MASK that
    picks the character; `face_s`, `eye_s`: the core.Settings of the face pass and of the eye pass;
    `max_height`: px, a taller face skips the face pass. A pass at denoise 0 is off.

    `last_faces`, `last_first_pass`: the node's nodes/common.LastResult of the faces SAM 3 finds (decided by the
    image, sam3_model and threshold) and of each frame's first face pass, the face detailed first (decided by those,
    the models, the mask, the face pass's settings and max_height), reused while those are unchanged: an eye
    setting changes neither. Only the first face's: every later face pass samples the frame the eye pass before it
    left. None: each runs."""
    from ...libs.reuse import step

    b, h, w, c = image.shape
    face_pass, eyes_pass = face_pass and face_s.denoise > 0, eyes_pass and eye_s.denoise > 0
    if not (face_pass or eyes_pass):  # nothing to detail: SAM 3 is not loaded, no model is cloned
        return image.to(output_dtype(image)), torch.zeros((b, h, w), dtype=output_dtype(image))
    loaded = []

    def sam3():
        """(SAM 3, its CLIP), loaded on first use: not at all when the faces are reused and the eye pass is off."""
        if not loaded:
            loaded.append(load(sam3_model))
        return loaded[0]

    def detect_faces():
        sam, clip = sam3()
        face_cond = text_condition(clip, FACE_PROMPT)
        return [find_faces(sam, face_cond, working_frame(image[i]), threshold) for i in range(b)]

    every_face = step(last_faces, (image,), (sam3_model, threshold), detect_faces,
                      "Face Detailer: face detection reused (inputs unchanged)")
    eyes_cond = text_condition(sam3()[1], EYES_PROMPT) if eyes_pass else None
    first_inputs = (image, model, model_no_lora, select, face_s.vae, face_s.positive, face_s.negative)
    first_key = (sam3_model, threshold, face_pass, max_height, face_s.seed, face_s.steps, face_s.cfg, face_s.sampler_name,
                 face_s.scheduler, face_s.denoise, face_s.size, face_s.crop_size)
    kept = None if last_first_pass is None else last_first_pass.reused(first_inputs, first_key)
    if kept is not None:
        logging.info("[BCNodes] Face Detailer: first face pass reused (inputs unchanged)")
    record = []  # per frame: (frame, changed) after its first face pass (None when it changed nothing), its Counters
    main = (model, differential(model))
    other = None if model_no_lora is None else (model_no_lora, differential(model_no_lora))
    out = torch.empty((b, h, w, c), dtype=output_dtype(image))
    changed = torch.zeros((b, h, w), dtype=output_dtype(image))
    found, passes, left, no_face, missed = 0, Counter(), Counter(), [], []  # for the run's console line
    for i in range(b):
        frame = working_frame(image[i])
        faces = every_face[i]
        chosen = character(faces, None if select is None else fit_mask_frame(select, i, h, w, b) > 0.5)
        found += len(faces)
        no_face += [] if faces else [str(i + 1)]
        missed += [str(i + 1)] if faces and chosen is None else []
        order = [] if chosen is None else [(faces[chosen], main)]
        if other is not None:
            order += [(face, other) for n, face in enumerate(faces) if n != chosen]
        else:
            left["other faces (model_no_lora not connected)"] += len(faces) - len(order)
        first = (None, Counter(), Counter())
        for n, (face, (connected, sampler)) in enumerate(order):
            _, top, _, bottom = bounds(face)
            if bottom - top < MIN_FACE_HEIGHT:
                left[f"faces under {MIN_FACE_HEIGHT} px"] += 1
                continue
            if n == 0 and kept is not None:
                first = kept[i]
                if first[0] is not None:
                    frame.copy_(first[0][0])
                    changed[i].copy_(first[0][1])
            else:
                tally = _face_step(frame, face, connected, sampler, face_s, changed[i], face_pass, max_height, bottom - top)
                if n == 0:
                    first = ((frame.clone(), changed[i].clone()) if tally[0]["face"] else None, *tally)
                passes.update(tally[0])
                left.update(tally[1])
            if n == 0 and kept is not None:
                passes.update(first[1])
                left.update(first[2])
            if eyes_pass:
                eyes = find_part(sam3()[0], eyes_cond, frame, face, threshold)
                ran = eyes is not None and _detail(frame, eyes, connected, sampler, eye_s, changed[i])
                passes["eye"] += ran
                left["eye passes with no eyes found" if eyes is None else f"eye passes at eye_size {eye_s.size} px or more"] += not ran
        record.append(first)
        out[i] = frame
    if kept is None and last_first_pass is not None:
        last_first_pass.keep(first_inputs, first_key, record)
    line = (f"[BCNodes] Face Detailer: frames: {b}, faces found: {found}, face passes: {passes['face']}, eye passes: "
            f"{passes['eye']}")
    line += "; left as they are: " + ", ".join(f"{why}: {n}" for why, n in left.items() if n) if any(left.values()) else ""
    line += f"; the mask overlaps no face on frames {first_names(missed)}: no character" if missed else ""
    line += f"; no face on frames {first_names(no_face)}" if no_face else ""
    logging.log(logging.INFO if passes.total() and not missed else logging.WARNING, line)
    return out, changed
