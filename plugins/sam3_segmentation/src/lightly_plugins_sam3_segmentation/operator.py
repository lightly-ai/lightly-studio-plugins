"""SAM3 instance segmentation plugin for Lightly Studio."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple
from uuid import UUID

import cv2
import PIL.Image
import torch
from lightly_studio.models.annotation.annotation_base import (
    AnnotationCreate,
    AnnotationType,
)
from lightly_studio.models.annotation_label import AnnotationLabelCreate
from lightly_studio.models.collection import SampleType
from lightly_studio.models.video import VideoFrameTable
from lightly_studio.plugins.base_operator import BaseOperator, OperatorResult
from lightly_studio.plugins.operator_context import ExecutionContext, OperatorScope
from lightly_studio.plugins.parameter import (
    BaseParameter,
    BoolParameter,
    FloatParameter,
    StringParameter,
    TableParameter,
)
from lightly_studio.resolvers import (
    annotation_label_resolver,
    annotation_resolver,
    collection_resolver,
    image_resolver,
    video_frame_resolver,
)
from lightly_studio.resolvers.image_filter import ImageFilter
from lightly_studio.resolvers.sample_resolver.sample_filter import SampleFilter
from lightly_studio.resolvers.video_frame_resolver.video_frame_filter import (
    VideoFrameFilter,
)
from sqlmodel import Session
from transformers import Sam3Model, Sam3Processor

from lightly_plugins_sam3_segmentation.utils import prepare_segmentation_entries

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_ID = "facebook/sam3"

PARAM_MODEL_ID = "model_id"
PARAM_PROMPTS = "prompts"
PARAM_CONFIDENCE_THRESHOLD = "confidence_threshold"
PARAM_BOUNDING_BOXES_ONLY = "bounding_boxes_only"
PARAM_COLLECTION_NAME = "collection_name"

COLUMN_PROMPT = "prompt"
COLUMN_LABEL = "label"

# OpenCV ignores rotation metadata, so frames are rotated as lightly_studio displays them.
_ROTATION_MAP: dict[int, int | None] = {
    0: None,
    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_CLOCKWISE,
}


class PromptRow(NamedTuple):
    """One prompt-table row: what to segment and the label its detections get."""

    prompt: str
    label: str


@dataclass
class SAM3SegmentationOperator(BaseOperator):
    """Instance segmentation using SAM3 driven by a table of prompts and labels."""

    name: str = "SAM3"
    description: str = (
        "Automatic instance segmentation using SAM3 (facebook/sam3) from a table of text "
        "prompts. Requires HuggingFace access — authenticate with `hf auth login` first."
    )
    _model: Any = dataclasses.field(default=None, init=False, repr=False)
    _processor: Any = dataclasses.field(default=None, init=False, repr=False)
    _model_device: str = dataclasses.field(default="", init=False, repr=False)
    _loaded_model_id: str = dataclasses.field(default="", init=False, repr=False)

    @property
    def parameters(self) -> list[BaseParameter]:
        return [
            StringParameter(
                name=PARAM_MODEL_ID,
                required=True,
                default=_DEFAULT_MODEL_ID,
                description="HuggingFace model ID (e.g. 'facebook/sam3' or 'facebook/sam3.1')",
            ),
            TableParameter(
                name=PARAM_PROMPTS,
                required=True,
                description=(
                    "One prompt per row. Detections are annotated with the row's "
                    "label, or with the prompt if the label is empty."
                ),
                columns=[
                    StringParameter(
                        name=COLUMN_PROMPT,
                        description="What to segment, e.g. 'person'.",
                    ),
                    StringParameter(
                        name=COLUMN_LABEL,
                        description=(
                            "Annotation label for this prompt's detections. "
                            "Leave empty to use the prompt."
                        ),
                        required=False,
                    ),
                ],
                default=[{COLUMN_PROMPT: "person", COLUMN_LABEL: "person"}],
            ),
            FloatParameter(
                name=PARAM_CONFIDENCE_THRESHOLD,
                required=False,
                default=0.5,
                description="Minimum confidence score for keeping a prediction",
            ),
            BoolParameter(
                name=PARAM_BOUNDING_BOXES_ONLY,
                required=False,
                default=False,
                description="Store bounding boxes instead of segmentation masks.",
            ),
            StringParameter(
                name=PARAM_COLLECTION_NAME,
                required=True,
                default="SAM3_auto_label",
                description="The target annotation collection name.",
            ),
        ]

    @property
    def supported_scopes(self) -> list[OperatorScope]:
        return [OperatorScope.IMAGE, OperatorScope.VIDEO_FRAME]

    def _load_model(self, model_id: str, device: str) -> None:
        if (
            self._model is not None
            and self._model_device == device
            and self._loaded_model_id == model_id
        ):
            return

        logger.info("Loading SAM3 model (%s) on device: %s", model_id, device)
        # `facebook/sam3` may resolve to the video processor through AutoProcessor in
        # recent `transformers` builds. Load the image SAM3 classes explicitly so
        # text-prompted image segmentation stays on the correct code path.
        self._model = Sam3Model.from_pretrained(model_id).to(device).eval()  # type: ignore[arg-type,unused-ignore]
        self._processor = Sam3Processor.from_pretrained(model_id)
        self._model_device = device
        self._loaded_model_id = model_id

    def _segment_image(
        self,
        *,
        image: PIL.Image.Image,
        prompt_rows: list[PromptRow],
        image_size: tuple[int, int],
        confidence_threshold: float,
        include_rle: bool,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Segment one image with every prompt, returning (label, detection) pairs."""
        width, height = image_size
        device = self._model_device
        detections: list[tuple[str, dict[str, Any]]] = []

        with torch.no_grad():
            image_inputs = self._processor(images=image, return_tensors="pt").to(device)
            vision_embeds = self._model.get_vision_features(
                pixel_values=image_inputs["pixel_values"]
            )

            text_inputs = self._processor(
                text=[row.prompt for row in prompt_rows], return_tensors="pt"
            ).to(device)
            outputs = self._model(
                vision_embeds=_expand_vision_embeds(vision_embeds, len(prompt_rows)),
                **text_inputs,
            )
            results = self._processor.post_process_instance_segmentation(
                outputs,
                threshold=confidence_threshold,
                target_sizes=[(height, width)] * len(prompt_rows),
            )

        for row, result in zip(prompt_rows, results):
            entries = prepare_segmentation_entries(
                boxes=result["boxes"],
                masks=result["masks"],
                scores=result["scores"],
                image_size=image_size,
                include_rle=include_rle,
            )
            detections += [(row.label, entry) for entry in entries]

        return detections

    def _build_runtime_error_result(self, exc: Exception) -> OperatorResult:
        logger.exception("SAM3 segmentation failed: %s", exc)
        return OperatorResult(
            success=False,
            message=(
                "SAM3 segmentation failed. Verify HuggingFace access for the selected "
                "model, run `hf auth login`, and check the logs for details."
            ),
        )

    def execute(
        self,
        *,
        session: Session,
        context: ExecutionContext,
        parameters: dict[str, Any],
    ) -> OperatorResult:
        model_id: str = parameters.get(PARAM_MODEL_ID, _DEFAULT_MODEL_ID)
        try:
            prompt_rows = _parse_prompt_rows(parameters.get(PARAM_PROMPTS))
        except ValueError as exc:
            return OperatorResult(success=False, message=str(exc))
        if not prompt_rows:
            return OperatorResult(
                success=False,
                message="Please provide at least one prompt.",
            )
        confidence_threshold: float = parameters.get(PARAM_CONFIDENCE_THRESHOLD, 0.5)

        bounding_boxes_only = bool(parameters.get(PARAM_BOUNDING_BOXES_ONLY, False))

        device = _select_device()
        collection_name_value = parameters.get(PARAM_COLLECTION_NAME)
        if collection_name_value is None:
            return OperatorResult(
                success=False,
                message="Please provide a collection name.",
            )
        collection_name: str = collection_name_value

        collection = collection_resolver.get_by_id(
            session=session, collection_id=context.collection_id
        )
        if collection is None:
            return OperatorResult(success=False, message="Collection not found.")

        sample_images: Iterator[tuple[UUID, PIL.Image.Image | None]]
        if collection.sample_type == SampleType.VIDEO_FRAME:
            frame_filter: VideoFrameFilter | None = None
            if isinstance(context.context_filter, SampleFilter):
                frame_filter = VideoFrameFilter(sample_filter=context.context_filter)
            elif isinstance(context.context_filter, VideoFrameFilter):
                frame_filter = context.context_filter

            frames = list(
                video_frame_resolver.get_all_by_collection_id(
                    session=session,
                    collection_id=context.collection_id,
                    video_frame_filter=frame_filter,
                ).samples
            )
            sample_count = len(frames)
            sample_images = _read_video_frames(frames)
        else:
            image_filter: ImageFilter | None = None
            if isinstance(context.context_filter, SampleFilter):
                image_filter = ImageFilter(sample_filter=context.context_filter)
            elif isinstance(context.context_filter, ImageFilter):
                image_filter = context.context_filter

            images = list(
                image_resolver.get_all_by_collection_id(
                    session=session,
                    collection_id=context.collection_id,
                    filters=image_filter,
                ).samples
            )
            sample_count = len(images)
            sample_images = (
                (image.sample_id, _open_image(image.file_path_abs)) for image in images
            )

        if sample_count == 0:
            return OperatorResult(
                success=True,
                message="No samples found for current view.",
            )

        try:
            self._load_model(model_id, device)
        except Exception as exc:
            return self._build_runtime_error_result(exc)

        detections: list[tuple[UUID, str, dict[str, Any]]] = []
        for sample_id, image in sample_images:
            if image is None:
                continue

            try:
                image_detections = self._segment_image(
                    image=image,
                    prompt_rows=prompt_rows,
                    image_size=image.size,
                    confidence_threshold=confidence_threshold,
                    include_rle=not bounding_boxes_only,
                )
            except Exception as exc:
                return self._build_runtime_error_result(exc)

            detections += [
                (sample_id, label, entry) for label, entry in image_detections
            ]

        if not detections:
            return OperatorResult(
                success=True,
                message="Segmentation complete. No annotations created.",
            )

        label_ids = {
            row.label: _get_or_create_label(
                session=session, dataset_id=collection.dataset_id, label_name=row.label
            )
            for row in prompt_rows
        }

        # A segmentation annotation carries its bounding box as well, so storing
        # masks already covers both. Boxes-only drops the mask on purpose.
        annotation_type = (
            AnnotationType.OBJECT_DETECTION
            if bounding_boxes_only
            else AnnotationType.SEGMENTATION_MASK
        )

        annotation_creates: list[AnnotationCreate] = []
        for sample_id, label, entry in detections:
            x, y, w, h = entry["box"]
            annotation_creates.append(
                AnnotationCreate(
                    annotation_label_id=label_ids[label],
                    annotation_type=annotation_type,
                    parent_sample_id=sample_id,
                    confidence=entry["score"],
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    segmentation_mask=entry["rle"],
                )
            )

        annotation_resolver.create_many(
            session=session,
            parent_collection_id=context.collection_id,
            annotations=annotation_creates,
            collection_name=collection_name,
        )
        return OperatorResult(
            success=True,
            message=f"Segmentation complete. Created {len(annotation_creates)} annotations.",
        )


def _parse_prompt_rows(rows: Any) -> list[PromptRow]:
    """Read the prompt table, which reaches the operator unvalidated.

    Raises `ValueError` on a row whose prompt is empty, rather than dropping it, so a
    half-filled row is reported instead of silently segmenting against fewer prompts.
    """
    if not isinstance(rows, list):
        return []

    parsed: list[PromptRow] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        # A cell holding null reaches us as None, which `str()` would turn into "None".
        prompt = str(row.get(COLUMN_PROMPT) or "").strip()
        if not prompt:
            raise ValueError(f"Row {index + 1} has an empty prompt.")
        label = str(row.get(COLUMN_LABEL) or "").strip() or prompt
        parsed.append(PromptRow(prompt=prompt, label=label))

    return parsed


def _open_image(path: str) -> PIL.Image.Image | None:
    try:
        with PIL.Image.open(path) as opened_image:
            return opened_image.convert("RGB")
    except Exception:
        logger.warning("Could not open image: %s — skipping.", path)
        return None


def _read_video_frames(
    frames: Sequence[VideoFrameTable],
) -> Iterator[tuple[UUID, PIL.Image.Image | None]]:
    """Decode frames as RGB images, keeping one capture open per video.

    Relies on the frames being grouped by video, as the frame resolver returns them.
    """
    capture: cv2.VideoCapture | None = None
    capture_path = ""
    try:
        for frame in frames:
            if capture is None or capture_path != frame.video.file_path_abs:
                if capture is not None:
                    capture.release()
                capture_path = frame.video.file_path_abs
                capture = cv2.VideoCapture(capture_path)

            capture.set(cv2.CAP_PROP_POS_FRAMES, frame.frame_number)
            ok, bgr = capture.read()
            if not ok:
                logger.warning(
                    "Could not read frame %d of %s — skipping.",
                    frame.frame_number,
                    capture_path,
                )
                yield frame.sample_id, None
                continue

            rotate_code = _ROTATION_MAP.get(frame.rotation_deg)
            if rotate_code is not None:
                bgr = cv2.rotate(bgr, rotate_code)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield frame.sample_id, PIL.Image.fromarray(rgb)
    finally:
        if capture is not None:
            capture.release()


def _select_device() -> str:
    """Pick the fastest device SAM3 can run on."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _expand_vision_embeds(vision_embeds: Any, batch_size: int) -> Any:
    """Repeat one image's vision features across `batch_size` prompts.

    SAM3 does not broadcast text features on the text-only path, so the vision and text
    batch dimensions have to match.
    """
    return dataclasses.replace(
        vision_embeds,
        fpn_hidden_states=tuple(
            tensor.expand(batch_size, *tensor.shape[1:])
            for tensor in vision_embeds.fpn_hidden_states
        ),
        fpn_position_encoding=tuple(
            tensor.expand(batch_size, *tensor.shape[1:])
            for tensor in vision_embeds.fpn_position_encoding
        ),
    )


def _get_or_create_label(session: Session, dataset_id: UUID, label_name: str) -> UUID:
    label = annotation_label_resolver.get_by_label_name(
        session=session, dataset_id=dataset_id, label_name=label_name
    )
    if label is None:
        label = annotation_label_resolver.create(
            session=session,
            label=AnnotationLabelCreate(
                dataset_id=dataset_id, annotation_label_name=label_name
            ),
        )
    return label.annotation_label_id
