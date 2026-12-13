# Anima Reference Adapter by ElectronGirl, licensed under Apache-2.0; adapter LoRA: CircleStone Non-Commercial
# https://github.com/ArcAnima/ComfyUI-Anima-Ref-Adapter
# https://huggingface.co/ElectronGirl/anima-ref-adapter
# SnapRef reference adapters by 0ppxnhximxr, licensed under Apache-2.0; adapter LoRA: CircleStone Non-Commercial
# https://github.com/ArcAnima/SnapRef
# https://huggingface.co/0ppxnhximxr/snapref-v1b
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Literal, cast

import torch
from safetensors import safe_open

import comfy.ldm.common_dit
import comfy.model_prefetch
import comfy.patcher_extension
import comfy.utils
import folder_paths
from comfy.ldm.cosmos.predict2 import Attention, MiniTrainDIT
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention_masked
from comfy.model_base import BaseModel
from comfy.model_patcher import ModelPatcher
from comfy.model_sampling import ModelSamplingDiscrete
from comfy.sd import CLIP, VAE
from comfy_api.latest import io

from ...negpip.anima_negpip import COND_NEGPIP_MASK_KEY, NEGPIP_MASK_KEY
from .ref_cond import REF_MODES, PPMRefCond, resolve_ref_mode


@dataclass(slots=True)
class AnimaRefState:
    key: ClassVar[str] = "ppm_anima_ref"

    biases: tuple[float, ...] = ()
    uncond: bool = False
    fidelity: float = 1.0
    off: bool = False


@dataclass(slots=True)
class AnimaRefLoRAModule:
    down: torch.Tensor
    up: torch.Tensor
    scale: float


class AnimaRefAdapter:
    def __init__(self, path: str) -> None:
        with safe_open(path, "pt") as handle:
            metadata = handle.metadata() or {}
        snapref: dict[str, Any] = json.loads(metadata.get("anima_ref_kv", "{}"))
        anima_ref: dict[str, Any] = json.loads(metadata.get("anima_ref_adapter", "{}"))
        role_ref = metadata.get("anima_role_ref_kv_version")
        if snapref.get("format") == "anima_ref_kv/1" or role_ref is not None:
            self.t_index = float(snapref.get("ref_t", 10))
            self.offset_h = 0.0
            self.offset_w = 0.0
            self.centred: bool = True
            self.ref_cross_attn = True
            self.ref_in_uncond: bool = False
            self.modes: list[str] = list(snapref.get("modes", []))
            self.modes_by_type: dict[str, str] = dict(zip(REF_MODES, self.modes))
            self.ref_megapixels = 0.5625 if role_ref is not None else 1.0
            self.ref_text_source: Literal["caption", "prompt"] = "prompt" if role_ref is not None else "caption"
        elif len(anima_ref) > 0:
            if anima_ref.get("arch") != "asym":
                raise ValueError(f"{path} is a joint Anima reference adapter; only asymmetric adapters are supported")
            slot = anima_ref.get("slots", {}).get("character", {})
            self.t_index = float(slot.get("t", 1))
            self.offset_h = float(slot.get("offset_h", anima_ref.get("ref_offset_h", 1.0)))
            self.offset_w = float(slot.get("offset_w", anima_ref.get("ref_offset_w", 0.0)))
            self.centred: bool = False
            self.ref_cross_attn: bool = bool(anima_ref.get("ref_cross_attn", True))
            self.ref_in_uncond: bool = True
            self.modes: list[str] = []
            self.modes_by_type: dict[str, str] = {}
            self.ref_megapixels = 1.0
            self.ref_text_source = "prompt"
        else:
            raise ValueError(f"{path} is not an Anima reference adapter")
        tensor_dict: dict[str, torch.Tensor] = comfy.utils.load_torch_file(path, safe_load=True)
        self.mode_embed: torch.Tensor | None = tensor_dict.get("anima_ref_kv.mode_embed")
        self.streams = self._streams(path, tensor_dict)
        self.branches = self._branches(path, snapref, tensor_dict)
        self.blocks = {
            int(module.split(".")[1])
            for weights in [
                *self.streams.values(),
                *(modules for streams in self.branches.values() for modules in streams.values()),
            ]
            for module in weights
            if module.startswith("blocks.")
        }

    def new_state(
        self, refs: list[tuple[torch.Tensor, float, str, str, str]], strength_norm: str, gain: float, fidelity: float = 1.0
    ) -> "AnimaRefSamplingState":
        modes = [ref[3] for ref in refs]
        ref_branches = [ref[4] for ref in refs]
        strengths = [ref[1] for ref in refs]
        if strength_norm == "reference count" and refs:
            divisor = math.log(len(refs))
        elif strength_norm == "strength sum" and refs:
            divisor = math.log(sum(strengths))
        else:
            divisor = 0.0
        biases = tuple(gain + math.log(strength) - divisor for strength in strengths)
        return AnimaRefSamplingState(
            self,
            settings=AnimaRefState(biases=biases, fidelity=fidelity),
            refs=refs,
            ref_modes=modes,
            ref_branches=ref_branches,
        )

    def prepare_references(
        self,
        refs: list[dict[str, Any]],
        ref_caption: str,
        multi_layout: str,
        mode: str,
        two_characters: bool = False,
    ) -> list[tuple[torch.Tensor, float, str, str, str]]:
        images = []
        for entry in refs:
            resolved = resolve_ref_mode(entry.get("mode"), mode)
            ref_mode = self.modes_by_type.get(resolved, resolved)
            row_mode = branch_mode = ref_mode
            if two_characters and ref_mode in ("cs", "char"):
                row_mode, branch_mode = ("duo", "duo") if ref_mode == "cs" else ("char", "duo")
            images.append(
                (
                    entry["image"][0:1],
                    float(entry.get("strength", 1.0)),
                    str(entry.get("caption", "")),
                    row_mode,
                    branch_mode,
                )
            )
        images = [image for image in images if image[1] > 0.0]
        characters = sum(image[4] == "duo" for image in images)
        if characters:
            if characters > 2:
                raise ValueError("with two characters on, give one picture per character, 2 at most")
            if not self._supports_two_characters():
                raise ValueError("this adapter has no two-character branch; use snapref_v3 or later")
            if multi_layout == "stitch" and len(images) > 1:
                raise ValueError("two characters need multi_layout 'separate'")
        if multi_layout == "stitch" and len(images) > 1:
            if len({image[3] for image in images}) > 1:
                raise ValueError("stitched references must share one mode")
            stitched = self._stitch([image[0] for image in images])
            return [
                (stitched, 1.0, ref_caption.strip() or images[0][2].strip(), images[0][3], images[0][4])
            ]
        return [
            (pixels, strength, caption.strip() or ref_caption.strip(), row_mode, branch_mode)
            for pixels, strength, caption, row_mode, branch_mode in images
        ]

    @staticmethod
    def _stitch(pixels: list[torch.Tensor]) -> torch.Tensor:
        height = pixels[0].shape[1]
        parts = [
            comfy.utils.common_upscale(
                image.movedim(-1, 1),
                max(1, round(image.shape[2] * height / image.shape[1])),
                height,
                "lanczos",
                "disabled",
            ).movedim(1, -1)
            for image in pixels
        ]
        return torch.cat(parts, dim=2)

    def _reference_pixels(self, pixels: torch.Tensor, megapixels: float) -> torch.Tensor:
        trained = megapixels if megapixels > 0.0 else self.ref_megapixels
        scale = min(1.0, (trained * 1024 * 1024 / (pixels.shape[1] * pixels.shape[2])) ** 0.5)
        width, height = (max(16, int(d * scale) // 16 * 16) for d in (pixels.shape[2], pixels.shape[1]))
        return comfy.utils.common_upscale(pixels.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)

    def _ref_text(self, clip: CLIP | None, captions: list[str]) -> list[dict[str, Any] | None] | None:
        if clip is None:
            return None
        encode_empty = self.ref_text_source == "caption"
        encoded: dict[str, dict[str, Any]] = {}
        for caption in captions:
            if (caption or encode_empty) and caption not in encoded:
                text, extra = clip.encode_from_tokens_scheduled(clip.tokenize(caption))[0]
                encoded[caption] = {"cross_attn": text, **extra}
        texts = [encoded.get(caption) for caption in captions]
        return texts if any(texts) else None

    def _block_map(self, num_blocks: int) -> list[int]:
        if not self.blocks:
            return list(range(num_blocks))
        if num_blocks == 40 and self.blocks <= set(range(28)):
            inserted = (2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36)
            return [block for block in range(40) if block not in inserted]
        if self.blocks <= set(range(num_blocks)):
            return list(range(num_blocks))
        raise ValueError(f"the adapter covers blocks up to {max(self.blocks)}, the model has {num_blocks} blocks")

    def _supports_two_characters(self) -> bool:
        branches = self.branches.get("duo", {})
        if not {"duo", "char"} <= set(self.modes) or self.mode_embed is None:
            return False
        if self.mode_embed.shape[0] < len(self.modes):
            return False
        return "ref" in branches and "tgt" in branches

    @staticmethod
    def _weight(tensor_dict: dict[str, torch.Tensor], key: str) -> torch.Tensor:
        weight, scale = tensor_dict[key], tensor_dict.get(key + "_scale")
        return weight if scale is None else (weight.float() * scale).to(torch.bfloat16)

    @staticmethod
    def _streams(path: str, tensor_dict: dict[str, torch.Tensor]) -> dict[str | None, dict[str, AnimaRefLoRAModule]]:
        streams: dict[str | None, dict[str, AnimaRefLoRAModule]] = {}
        for key in tensor_dict:
            if not key.endswith((".lora_down", ".lora_down.weight")):
                continue
            stem = key.removesuffix(".weight").removesuffix(".lora_down")
            if stem.startswith("diffusion_model."):
                stream, module = None, stem[len("diffusion_model.") :]
            else:
                _, stream, module = stem.split(".", 2)
            down = AnimaRefAdapter._weight(tensor_dict, key)
            up = AnimaRefAdapter._weight(tensor_dict, key.replace("lora_down", "lora_up"))
            streams.setdefault(stream, {})[module] = AnimaRefLoRAModule(
                down, up, float(tensor_dict[stem + ".alpha"]) / down.shape[0]
            )
        if not streams:
            raise ValueError(f"{path} is not an Anima reference adapter")
        return streams

    @staticmethod
    def _branches(
        path: str, metadata: dict[str, Any], tensor_dict: dict[str, torch.Tensor]
    ) -> dict[str, dict[str, dict[str, AnimaRefLoRAModule]]]:
        prefix = "anima_ref_kv.branch."
        found: dict[str, dict[str, AnimaRefLoRAModule]] = {}
        for key in tensor_dict:
            if not key.startswith(prefix) or not key.endswith(".down"):
                continue
            stem = key[: -len(".down")]
            name, module = stem[len(prefix) :].split(".", 1)
            down = AnimaRefAdapter._weight(tensor_dict, stem + ".down")
            up = AnimaRefAdapter._weight(tensor_dict, stem + ".up")
            found.setdefault(name, {})[module] = AnimaRefLoRAModule(
                down, up, float(tensor_dict[stem + ".alpha"]) / down.shape[0]
            )
        branches: dict[str, dict[str, dict[str, AnimaRefLoRAModule]]] = {}
        for name, spec in (metadata.get("branches") or {}).items():
            if name not in found:
                continue
            stream = spec.get("stream")
            if stream not in ("ref", "tgt") or spec.get("combine", "add") != "add":
                raise ValueError(f"{path} branch {name} needs the ref or tgt stream and the add combine")
            modules = found.pop(name)
            for mode in spec.get("modes") or ():
                streams = branches.setdefault(mode, {})
                if stream in streams:
                    raise ValueError(f"{path} has more than one {stream} branch for mode {mode}")
                streams[stream] = modules
        if found:
            raise ValueError(f"{path} has {', '.join(found)} branch weights without a branches metadata entry")
        return branches


@dataclass(slots=True)
class AnimaRefCall:
    stream: Literal["tgt", "ref"] = "tgt"
    ref_mode: str = ""
    ref_branch: str = ""
    span: tuple[int, int] = (0, 0)
    rows: torch.Tensor | None = None
    row_offsets: torch.Tensor | None = None
    using_ref: bool = False


@dataclass(slots=True)
class AnimaRefSamplingState:
    adapter: AnimaRefAdapter
    settings: AnimaRefState
    refs: list[tuple[torch.Tensor, float, str, str, str]]
    sizes: list[int] = field(default_factory=list)
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    use_lora: bool = True
    use_ref: bool = True
    ref_modes: list[str] = field(default_factory=list)
    ref_branches: list[str] = field(default_factory=list)
    ref_latents: list[torch.Tensor] = field(default_factory=list)
    ref_texts: list[dict[str, Any] | None] = field(default_factory=list)
    process_latent_in: Callable[[torch.Tensor], torch.Tensor] | None = None
    call: AnimaRefCall = field(default_factory=AnimaRefCall)

    @property
    def biased(self) -> bool:
        return any(bias != 0.0 for bias in self.settings.biases)

    def _capture(self, index: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if index not in self.kv:
            total = sum(self.sizes)
            with comfy.model_prefetch.pause_malloc_graph():
                self.kv[index] = (
                    k.new_empty((k.shape[0], total, *k.shape[2:])),
                    v.new_empty((v.shape[0], total, *v.shape[2:])),
                )
        start, end = self.call.span
        self.kv[index][0][:, start:end].copy_(k)
        self.kv[index][1][:, start:end].copy_(v)

    @staticmethod
    def _previous(func):
        return getattr(func, AnimaRefState.key, func)

    @staticmethod
    def _wrapped(func, previous):
        setattr(func, AnimaRefState.key, previous)
        return func

    @staticmethod
    def _rope_rotations(position, freqs):
        angle = torch.outer(position, freqs)
        return torch.stack([angle.cos(), -angle.sin(), angle.sin(), angle.cos()], dim=-1).unflatten(-1, (2, 2))

    @staticmethod
    def _ref_frame_rope(pos_embedder, frame_emb_H_W_D_2_2, t_index, h_offset, w_offset):
        height, width = frame_emb_H_W_D_2_2.shape[:2]
        device = frame_emb_H_W_D_2_2.device
        temporal_dim = pos_embedder.dim_temporal_range.numel()
        spatial_dim = pos_embedder.dim_spatial_range.numel()
        t_freqs = 1.0 / ((10000.0 * pos_embedder.t_ntk_factor) ** pos_embedder.dim_temporal_range.to(device))
        h_freqs = 1.0 / ((10000.0 * pos_embedder.h_ntk_factor) ** pos_embedder.dim_spatial_range.to(device))
        w_freqs = 1.0 / ((10000.0 * pos_embedder.w_ntk_factor) ** pos_embedder.dim_spatial_range.to(device))
        temporal = AnimaRefSamplingState._rope_rotations(
            torch.full((1,), float(t_index), device=device, dtype=torch.float), t_freqs
        )
        shifted_h = AnimaRefSamplingState._rope_rotations(
            torch.arange(height, device=device, dtype=torch.float) + h_offset, h_freqs
        )
        shifted_w = AnimaRefSamplingState._rope_rotations(
            torch.arange(width, device=device, dtype=torch.float) + w_offset, w_freqs
        )
        return torch.cat(
            [
                temporal.expand(height, width, temporal_dim, 2, 2),
                shifted_h.unsqueeze(1).expand(height, width, spatial_dim, 2, 2),
                shifted_w.unsqueeze(0).expand(height, width, spatial_dim, 2, 2),
            ],
            dim=2,
        )

    @staticmethod
    def _biased_attention(attn, q_B_S_H_D, k_B_S_H_D, v_B_S_H_D, sizes, biases, transformer_options, row_offsets=None):
        q, k, v = (t.permute(0, 2, 1, 3) for t in (q_B_S_H_D, k_B_S_H_D, v_B_S_H_D))
        mask = torch.zeros(
            (q.shape[0] if row_offsets is not None else 1, 1, 1, k.shape[2]), device=q.device, dtype=q.dtype
        )
        reference_start = k.shape[2] - sum(sizes)
        start = reference_start
        for size, bias in zip(sizes, biases):
            mask[..., start : start + size] = bias
            start += size
        if row_offsets is not None:
            mask[..., reference_start:] += row_offsets.to(device=q.device, dtype=q.dtype).view(-1, 1, 1, 1)
        out = optimized_attention_masked(
            q,
            k,
            v,
            attn.n_heads,
            mask,
            skip_reshape=True,
            preferred_attention=attn.comfy_attention,
            transformer_options=transformer_options,
        )
        return attn.output_dropout(attn.output_proj(out))

    def _resolve_reference_call(
        self, options: dict[str, Any], batch: int, device: torch.device
    ) -> AnimaRefCall:
        model_settings = self.settings
        override = options.get(AnimaRefState.key)
        if not isinstance(override, AnimaRefState):
            override = None
        uncond = model_settings.uncond or (override is not None and override.uncond)
        off = override is not None and override.off
        flags = options.get("cond_or_uncond") or [0]
        n = batch // len(flags)
        use = [
            self.use_ref
            and not off
            and (uncond or model_settings.fidelity < 1.0 or flag == 0 or self.adapter.ref_in_uncond)
            for flag in flags
        ]
        if n * len(flags) == batch:
            row_use = [use[row // n] for row in range(batch)]
        else:
            row_use = [any(use)] * batch
        rows = None if all(row_use) else [row for row, use_row in enumerate(row_use) if use_row]
        using_ref = bool(rows) or all(row_use)
        offset = 0.0 if model_settings.fidelity >= 1.0 else math.log(max(1.0 - model_settings.fidelity, 1e-6))
        row_offsets = None
        if (uncond or model_settings.fidelity < 1.0) and offset != 0.0:
            row_offsets = torch.tensor(
                [0.0 if flag == 0 else offset for flag in flags for _ in range(n)], device=device
            )
        return AnimaRefCall(
            using_ref=using_ref, rows=None if rows is None else torch.tensor(rows, device=device), row_offsets=row_offsets
        )

    @staticmethod
    def _parse_ref_blocks(block_list_str: str, num_blocks: int) -> dict[int, float]:
        weights: dict[int, float] = {}
        for item in block_list_str.split(","):
            item = item.strip()
            if not item:
                continue
            blocks, _, weight = item.partition(":")
            try:
                bounds = [int(b) for b in blocks.split("-")]
                weight = float(weight)
            except ValueError:
                raise ValueError(f"ref_blocks: cannot parse '{item}', expected '<block|start-end>:<weight>'") from None
            for index in range(max(0, bounds[0]), min(num_blocks, bounds[-1] + 1)):
                weights[index] = weight
        return weights

    def _register_lora_lifecycle(self, m: ModelPatcher, entries: list[AnimaRefLoRAModule]) -> None:
        resident = [(entry.down, entry.up) for entry in entries]

        def on_load(patcher: ModelPatcher, *_args) -> None:
            for entry in entries:
                entry.down, entry.up = entry.down.to(patcher.load_device), entry.up.to(patcher.load_device)

        def on_detach(_: ModelPatcher, *_args) -> None:
            for entry, (down, up) in zip(entries, resident):
                entry.down, entry.up = down, up

        m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_LOAD, AnimaRefState.key, on_load)
        m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_DETACH, AnimaRefState.key, on_detach)
        m.size = m.model_size() + sum(entry.down.nbytes + entry.up.nbytes for entry in entries)

    def apply(
        self,
        m: ModelPatcher,
        *,
        strength_model: float,
        strength_tgt: float,
        block_list: str,
        start_percent: float,
        end_percent: float,
        vae: VAE,
        clip: CLIP | None,
        megapixels: float,
    ) -> None:
        self._patch_model(m, strength_model, strength_tgt, block_list, start_percent, end_percent)
        self._encode_references(m, vae, clip, megapixels)

    def _encode_references(
        self,
        m: ModelPatcher,
        vae: VAE,
        clip: CLIP | None,
        megapixels: float,
    ) -> None:
        self.ref_latents = [
            vae.encode(self.adapter._reference_pixels(ref[0], megapixels)) for ref in self.refs
        ]
        self.ref_texts = []
        if self.adapter.ref_cross_attn:
            self.ref_texts = self.adapter._ref_text(clip, [ref[2] for ref in self.refs]) or []
        self.process_latent_in = m.get_model_object("process_latent_in")
        self.refs = []

    def _patch_model(
        self,
        m: ModelPatcher,
        strength_model: float,
        strength_tgt: float,
        block_list: str,
        start_percent: float,
        end_percent: float,
    ) -> None:
        adapter = self.adapter
        key: str = self.settings.key
        model_options = cast(dict[str, Any], m.model_options)
        model_options[key] = self.settings
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, key, self._clear_wrapper())
        num_blocks = len(cast(torch.nn.ModuleList, m.get_model_object("diffusion_model.blocks")))
        weights = self._parse_ref_blocks(block_list, num_blocks)
        strengths = {stream: strength_model * (strength_tgt if stream == "tgt" else 1.0) for stream in adapter.streams}
        if any(strengths.values()):
            blocks = adapter._block_map(num_blocks)
            modules = {module for stream in adapter.streams.values() for module in stream}
            branch_modes = dict.fromkeys(self.ref_branches)
            branch_streams = [adapter.branches[mode] for mode in branch_modes if mode in adapter.branches]
            modules |= {
                module for streams in branch_streams for modules in streams.values() for module in modules
            }
            for module in modules:
                if module.startswith("blocks."):
                    _, index, tail = module.split(".", 2)
                    target = f"blocks.{blocks[int(index)]}.{tail}"
                else:
                    target = module
                streams = {
                    stream: stream_weights[module]
                    for stream, stream_weights in adapter.streams.items()
                    if module in stream_weights
                }
                branch_loras: dict[str, dict[str, tuple[AnimaRefLoRAModule, ...]]] = {
                    mode: {
                        stream: (modules[module],) if module in modules else ()
                        for stream, modules in adapter.branches.get(mode, {}).items()
                    }
                    for mode in branch_modes
                }
                name = f"diffusion_model.{target}.forward"
                m.add_object_patch(name, self._lora_wrapper(m.get_model_object(name), streams, strengths, branch_loras))
            entries = [lora for stream in adapter.streams.values() for lora in stream.values()]
            entries += [
                lora for streams in branch_streams for modules in streams.values() for lora in modules.values()
            ]
            self._register_lora_lifecycle(m, entries)

        last_block = max((index for index in range(num_blocks) if weights.get(index, 1.0) != 0.0), default=-1)
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            key,
            self._capture_diffusion_wrapper(last_block),
        )
        for index in range(num_blocks):
            name = f"diffusion_model.blocks.{index}.self_attn.compute_attention"
            attn = cast(Attention, m.get_model_object(f"diffusion_model.blocks.{index}.self_attn"))
            m.add_object_patch(
                name,
                self._kv_wrapper(m.get_model_object(name), attn, index, weights.get(index, 1.0)),
            )
            if not adapter.ref_cross_attn:
                name = f"diffusion_model.blocks.{index}.cross_attn.forward"
                cross = cast(Attention, m.get_model_object(f"diffusion_model.blocks.{index}.cross_attn"))
                m.add_object_patch(name, self._cross_attn_wrapper(m.get_model_object(name), cross))

        if start_percent <= 0.0 and end_percent >= 1.0:
            return
        sampling = cast(ModelSamplingDiscrete, m.get_model_object("model_sampling"))
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.CALC_COND_BATCH,
            key,
            self._window_wrapper(
                sampling.percent_to_sigma(start_percent),
                sampling.percent_to_sigma(end_percent),
            ),
        )

    def _encode_reference(self, dm, ref, context, fps, transformer_options, last_block, ref_rope):
        ref = comfy.ldm.common_dit.pad_to_patch_size(ref, (dm.patch_temporal, dm.patch_spatial, dm.patch_spatial))
        x_emb, _, extra = dm.prepare_embedded_sequence(ref, fps=fps, padding_mask=None)
        _, _, height, width, _ = x_emb.shape
        rope_emb = self._ref_frame_rope(dm.pos_embedder, x_emb[0, 0], *ref_rope).flatten(0, 1).unsqueeze(1).unsqueeze(0)
        timesteps = ref.new_zeros(ref.shape[0], 1)
        t_emb, adaln = dm.t_embedder[1](dm.t_embedder[0](timesteps).to(x_emb.dtype))
        t_emb = dm.t_embedding_norm(t_emb)
        row_mode = self.call.ref_mode
        if self.adapter.mode_embed is not None and row_mode in self.adapter.modes:
            t_emb = t_emb + self.adapter.mode_embed[self.adapter.modes.index(row_mode)].to(t_emb)
        if x_emb.dtype == torch.float16:
            x = x_emb.float()
        else:
            x = x_emb
        for block in dm.blocks[: last_block + 1]:
            x = block(
                x,
                t_emb,
                context,
                rope_emb_L_1_1_D=rope_emb,
                adaln_lora_B_T_3D=adaln,
                extra_per_block_pos_emb=extra,
                transformer_options=transformer_options,
            )

    def _reference_text(
        self, dm: MiniTrainDIT, index: int, context: torch.Tensor, x: torch.Tensor, cache: dict[int, torch.Tensor]
    ) -> torch.Tensor:
        ref_text = self.ref_texts[index] if index < len(self.ref_texts) else None
        if ref_text is None or ref_text.get("cross_attn") is None:
            return context[:1].to(x.device, x.dtype)
        key = id(ref_text)
        cached = cache.get(key)
        if cached is not None:
            return cached.to(x.device, x.dtype)
        text = ref_text["cross_attn"].to(x.device, x.dtype)
        ids = ref_text.get("t5xxl_ids")
        preprocess = cast(Callable[..., torch.Tensor] | None, getattr(dm, "preprocess_text_embeds", None))
        if ids is not None and preprocess is not None:
            weights = ref_text.get("t5xxl_weights")
            text = preprocess(
                text,
                ids.unsqueeze(0).to(x.device),
                t5xxl_weights=None if weights is None else weights.unsqueeze(0).unsqueeze(-1).to(text),
            )
        text = text.to(x.device, x.dtype)
        cache[key] = text
        return text

    def _capture_diffusion_wrapper(self, last_block: int) -> Callable[..., torch.Tensor]:
        def capture_reference(
            executor: comfy.patcher_extension.WrapperExecutor,
            x: torch.Tensor,
            context: torch.Tensor,
            fps: torch.Tensor | None,
            kwargs: dict[str, Any],
        ) -> None:
            dm = cast(MiniTrainDIT, executor.class_obj)
            patch = dm.patch_spatial
            refs = [ref.to(x.device) for ref in self.ref_latents]
            if self.process_latent_in is not None:
                refs = [self.process_latent_in(ref).to(x.dtype) for ref in refs]
            else:
                refs = [ref.to(x.dtype) for ref in refs]
            refs = [ref.unsqueeze(2) if ref.ndim == 4 else ref for ref in refs]
            if not refs:
                return
            tokens_h, tokens_w = -(-x.shape[-2] // patch), -(-x.shape[-1] // patch)
            negpip_mask: torch.Tensor | None = kwargs.get(COND_NEGPIP_MASK_KEY)
            self.sizes = [
                -(-ref.shape[2] // dm.patch_temporal) * -(-ref.shape[-2] // patch) * -(-ref.shape[-1] // patch)
                for ref in refs
            ]
            by_ref = kwargs.get("transformer_options") or {}
            ref_options: dict[str, Any] = {}
            if "attn2_patch" in by_ref.get("patches", {}):
                ref_options["patches"] = {"attn2_patch": by_ref["patches"]["attn2_patch"]}
            self.kv, start = {}, 0
            text_cache: dict[int, torch.Tensor] = {}
            for index, ref in enumerate(refs):
                if ref.shape[0] > 1 and not self.adapter.ref_cross_attn:
                    ref = ref[:1]
                ref_h, ref_w = -(-ref.shape[-2] // patch), -(-ref.shape[-1] // patch)
                h_offset = round(self.adapter.offset_h * tokens_h)
                w_offset = round(self.adapter.offset_w * tokens_w)
                if self.adapter.centred:
                    h_offset += round((tokens_h - ref_h) / 2)
                    w_offset += round((tokens_w - ref_w) / 2)
                ref_rope = (self.adapter.t_index, h_offset, w_offset)
                self.call.ref_mode = self.ref_modes[index]
                self.call.ref_branch = self.ref_branches[index]
                self.call.span = (start, start + self.sizes[index])
                start += self.sizes[index]
                text = self._reference_text(dm, index, context, x, text_cache)
                ref_fps = fps
                if torch.is_tensor(fps) and fps.ndim and fps.shape[0] not in (1, ref.shape[0]):
                    ref_fps = fps[: ref.shape[0]]
                options = ref_options
                if negpip_mask is not None:
                    options = {**ref_options, NEGPIP_MASK_KEY: negpip_mask[: ref.shape[0]]}
                self.call.stream = "ref"
                try:
                    self._encode_reference(dm, ref, text, ref_fps, options, last_block, ref_rope)
                finally:
                    self.call.stream = "tgt"

        def _anima_ref_capture_diffusion_wrapper(
            executor: comfy.patcher_extension.WrapperExecutor,
            x: torch.Tensor,
            timesteps: torch.Tensor,
            context: torch.Tensor,
            fps: torch.Tensor | None = None,
            padding_mask: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            options = kwargs.get("transformer_options") or {}
            call = self._resolve_reference_call(options, x.shape[0], x.device)
            if not call.using_ref:
                return executor(x, timesteps, context, fps, padding_mask, **kwargs)
            if not self.kv:
                capture_reference(executor, x, context, fps, kwargs)
            self.call = call
            try:
                return executor(x, timesteps, context, fps, padding_mask, **kwargs)
            finally:
                self.call = AnimaRefCall()

        return _anima_ref_capture_diffusion_wrapper

    def _lora_wrapper(
        self,
        previous_forward: Callable[..., torch.Tensor],
        streams: dict[str | None, AnimaRefLoRAModule],
        strengths: dict[str | None, float],
        branches: dict[str, dict[str, tuple[AnimaRefLoRAModule, ...]]],
    ) -> Callable[..., torch.Tensor]:
        previous_forward = self._previous(previous_forward)

        def delta(lora: AnimaRefLoRAModule, x: torch.Tensor, strength: float) -> torch.Tensor:
            if lora.down.device != x.device or lora.down.dtype != x.dtype:
                lora.down, lora.up = lora.down.to(x.device, x.dtype), lora.up.to(x.device, x.dtype)
            return torch.nn.functional.linear(torch.nn.functional.linear(x, lora.down), lora.up) * (
                lora.scale * strength
            )

        def _anima_ref_lora_wrapper(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            out = previous_forward(x, *args, **kwargs)
            if not self.use_lora:
                return out
            key: str | None = self.call.stream if self.call.stream in streams else None
            if (lora := streams.get(key)) is not None:
                out = out + delta(lora, x, strengths[key])
            if self.call.stream == "ref":
                for branch in branches.get(self.call.ref_branch, {}).get("ref", ()):
                    out = out + delta(branch, x, strengths["ref"])
            elif self.call.using_ref:
                for branch_mode in dict.fromkeys(self.ref_branches):
                    for branch in branches.get(branch_mode, {}).get("tgt", ()):
                        branch_delta = delta(branch, x, strengths["tgt"])
                        rows = self.call.rows
                        if rows is not None and rows.numel() and int(rows.max()) < branch_delta.shape[0]:
                            mask = torch.zeros(branch_delta.shape[0], device=x.device, dtype=x.dtype)
                            mask[rows] = 1
                            branch_delta = branch_delta * mask.view(-1, *([1] * (branch_delta.ndim - 1)))
                        out = out + branch_delta
            return out

        return self._wrapped(_anima_ref_lora_wrapper, previous_forward)

    def _kv_wrapper(
        self, previous_compute_attention: Callable[..., torch.Tensor], attn: Attention, index: int, weight: float
    ) -> Callable[..., torch.Tensor]:
        previous_compute_attention = self._previous(previous_compute_attention)

        def _anima_ref_kv_wrapper(
            q: AttentionTensorContainer,
            k: AttentionTensorContainer,
            v: AttentionTensorContainer,
            transformer_options: dict[str, Any] | None = None,
        ) -> torch.Tensor:
            if self.call.stream == "ref":
                if weight != 0.0:
                    self._capture(index, k.peek(), v.peek())
                return previous_compute_attention(q, k, v, transformer_options)
            if not self.call.using_ref or not self.kv or weight == 0.0:
                return previous_compute_attention(q, k, v, transformer_options)

            def with_reference(
                q_rows: torch.Tensor, k_rows: torch.Tensor, v_rows: torch.Tensor, offsets: torch.Tensor | None
            ) -> torch.Tensor:
                ref_k, ref_v = self.kv[index]
                if ref_k.shape[0] != q_rows.shape[0]:
                    ref_k = ref_k.expand(q_rows.shape[0], *ref_k.shape[1:])
                    ref_v = ref_v.expand(q_rows.shape[0], *ref_v.shape[1:])
                if self.biased or offsets is not None:
                    return self._biased_attention(
                        attn,
                        q_rows,
                        torch.cat([k_rows, ref_k], dim=1),
                        torch.cat([v_rows, ref_v], dim=1),
                        self.sizes,
                        self.settings.biases,
                        transformer_options or {},
                        row_offsets=offsets,
                    )
                return previous_compute_attention(
                    AttentionTensorContainer(q_rows),
                    AttentionTensorContainer(torch.cat([k_rows, ref_k], dim=1)),
                    AttentionTensorContainer(torch.cat([v_rows, ref_v], dim=1)),
                    transformer_options,
                )

            q_t, k_t, v_t = q.peek(), k.peek(), v.peek()
            rows = self.call.rows
            if rows is None:
                mixed_out = with_reference(q_t, k_t, v_t, self.call.row_offsets)
                if weight == 1.0:
                    return mixed_out
                target_out = previous_compute_attention(
                    AttentionTensorContainer(q_t),
                    AttentionTensorContainer(k_t),
                    AttentionTensorContainer(v_t),
                    transformer_options,
                )
                return mixed_out + (1.0 - weight) * (target_out - mixed_out)

            selected_q, selected_k, selected_v = q_t[rows], k_t[rows], v_t[rows]
            offsets = None if self.call.row_offsets is None else self.call.row_offsets[rows]
            mixed_out = with_reference(selected_q, selected_k, selected_v, offsets)
            target_out = None
            if weight != 1.0:
                target_out = previous_compute_attention(
                    AttentionTensorContainer(q_t),
                    AttentionTensorContainer(k_t),
                    AttentionTensorContainer(v_t),
                    transformer_options,
                )
                mixed_out = mixed_out + (1.0 - weight) * (target_out[rows] - mixed_out)
            out = q_t.new_empty((q_t.shape[0], q_t.shape[1], mixed_out.shape[-1]))
            out[rows] = mixed_out
            selected = torch.zeros(q_t.shape[0], device=q_t.device, dtype=torch.bool)
            selected[rows] = True
            others = torch.arange(q_t.shape[0], device=q_t.device)[~selected]
            if others.numel() > 0:
                if target_out is not None:
                    out[others] = target_out[others]
                else:
                    out[others] = previous_compute_attention(
                        AttentionTensorContainer(q_t[others]),
                        AttentionTensorContainer(k_t[others]),
                        AttentionTensorContainer(v_t[others]),
                        transformer_options,
                    )
            return out

        return self._wrapped(_anima_ref_kv_wrapper, previous_compute_attention)

    def _cross_attn_wrapper(
        self, previous_forward: Callable[..., torch.Tensor], attn: Attention
    ) -> Callable[..., torch.Tensor]:
        previous_forward = self._previous(previous_forward)

        def _anima_ref_cross_attn_wrapper(
            x: torch.Tensor,
            context: torch.Tensor | None = None,
            rope_emb: torch.Tensor | None = None,
            transformer_options: dict[str, Any] = {},
        ) -> torch.Tensor:
            if self.call.stream != "ref":
                return previous_forward(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
            if attn.output_proj.bias is None and isinstance(attn.output_dropout, torch.nn.Identity):
                return x.new_zeros((*x.shape[:-1], attn.output_proj.out_features))
            zeros = x.new_zeros((*x.shape[:-1], attn.n_heads * attn.head_dim))
            return attn.output_dropout(attn.output_proj(zeros))

        return self._wrapped(_anima_ref_cross_attn_wrapper, previous_forward)

    def _clear_wrapper(self) -> Callable[..., torch.Tensor]:
        def _anima_ref_clear_wrapper(executor, *args, **kwargs):
            try:
                return executor(*args, **kwargs)
            finally:
                self.kv = {}
                self.call = AnimaRefCall()
                self.use_ref = True

        return _anima_ref_clear_wrapper

    def _window_wrapper(self, start_sigma: float, end_sigma: float) -> Callable[..., list[torch.Tensor]]:
        def _anima_ref_window_wrapper(
            executor: comfy.patcher_extension.WrapperExecutor,
            model: BaseModel,
            conds: list[list[dict[str, Any]] | None],
            x_in: torch.Tensor,
            timestep: torch.Tensor,
            model_options: dict[str, Any],
        ) -> list[torch.Tensor]:
            sigma: float = float(timestep[0])
            if end_sigma <= sigma <= start_sigma:
                return executor(model, conds, x_in, timestep, model_options)
            self.use_lora = False
            self.use_ref = False
            try:
                return executor(model, conds, x_in, timestep, model_options)
            finally:
                self.use_lora = True
                self.use_ref = True
                self.kv = {}
                self.call = AnimaRefCall()

        return _anima_ref_window_wrapper


class AnimaRefPPM(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AnimaRefPPM",
            display_name="Anima Reference (PPM)",
            category="model/patch/anima",
            search_aliases=["anima reference", "reference image", "character reference", "snapref"],
            description="Applies anima_ref, snapref or anima-role-ref-kv adapters to model and conds.\n"
            "References come from either `Reference Cond (PPM)` or `Reference Gallery (PPM)` nodes, each with its own strength and caption.",
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                PPMRefCond.Input(
                    "ppm_ref_cond",
                    tooltip="Reference from Reference Cond (PPM) or Reference Gallery (PPM) nodes.",
                ),
                io.Combo.Input(
                    "lora_name",
                    options=folder_paths.get_filename_list("loras"),
                    tooltip="The name of the reference LoRA.\nSupported LoRAs: `anima-ref-adapter`, `snapref`, `anima-role-ref-kv`.",
                ),
                io.Float.Input(
                    "strength_model",
                    default=1.0,
                    min=-100.0,
                    max=100.0,
                    step=0.01,
                    advanced=True,
                    tooltip="How strongly to apply the adapter LoRA weights. Should be set to 1.0 in almost any case.",
                ),
                io.Float.Input(
                    "strength_tgt",
                    default=1.0,
                    min=-100.0,
                    max=100.0,
                    step=0.01,
                    advanced=True,
                ),
                io.Combo.Input(
                    "mode",
                    options=REF_MODES,
                    default=REF_MODES[0],
                    tooltip="Default reference mode for references with `use global`, only for snapref adapters.",
                ),
                io.Boolean.Input(
                    "two_characters",
                    default=False,
                    tooltip="Use SnapRef v3 feature for two character references",
                ),
                io.Float.Input(
                    "fidelity",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Controls reference image injection into negative cond. 1.0 keeps it out of negative cond, and 0.0 fully injects it into negative cond."
                ),
                io.Float.Input(
                    "ref_strength_gain",
                    default=0.0,
                    min=-3.0,
                    max=3.0,
                    step=0.1,
                    advanced=True,
                    tooltip="Extra scaling on reference attention. Positive/negative value may increase/decrease reference strength and precision.\n"
                    "Added on top of the per-reference strengths.",
                ),
                io.Float.Input(
                    "ref_megapixels",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Reference is shrunk to this resolution.\n0.0 uses the resolution the adapter was trained at.",
                ),
                io.Combo.Input(
                    "multi_layout",
                    options=["separate", "stitch"],
                    default="separate",
                    advanced=True,
                    tooltip="separate: each reference is encoded on its own.\n"
                    "stitch: all references become one image, which is cheaper, but it drops per-reference strengths and captions.",
                ),
                io.Combo.Input(
                    "strength_norm",
                    options=["none", "reference count", "strength sum"],
                    default="none",
                    advanced=True,
                    tooltip="none: every reference is used with its strength value unchanged (like how it works in original snapref nodes).\n"
                    "reference count: divide each individual strength by the number of references.\n"
                    "strength sum: divide each individual strength by total strength sum.",
                ),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01),
                io.String.Input(
                    "block_list",
                    default="",
                    advanced=True,
                    tooltip="Per-block attention weight of the reference, e.g. '14-26:0.0, 27-39:0.3'. Anima 2B (Base) has 0-27 blocks, Anima 2.9B has 0-39. Decreasing weights of some blocks (i.e. `22:0.0` or `25:0.0` for Anima 2.9B) may reduce style leakage from reference image.",
                ),
                io.String.Input(
                    "ref_caption",
                    default="",
                    placeholder="Optional appearance caption for all references. References with their own non-empty caption ignore it.",
                    multiline=True,
                    optional=True,
                    tooltip="Optional appearance caption for all references. References with their own non-empty caption ignore it.",
                ),
            ],
            outputs=[io.Model.Output()],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        adapter = AnimaRefAdapter(folder_paths.get_full_path_or_raise("loras", kwargs["lora_name"]))
        refs = adapter.prepare_references(
            kwargs["ppm_ref_cond"],
            kwargs["ref_caption"],
            kwargs["multi_layout"],
            kwargs["mode"],
            bool(kwargs["two_characters"]),
        )
        if not refs:
            return io.NodeOutput(kwargs["model"])
        state = adapter.new_state(refs, kwargs["strength_norm"], kwargs["ref_strength_gain"], float(kwargs["fidelity"]))
        m: ModelPatcher = kwargs["model"].clone()
        state.apply(
            m,
            strength_model=kwargs["strength_model"],
            strength_tgt=kwargs["strength_tgt"],
            block_list=kwargs["block_list"],
            start_percent=kwargs["start_percent"],
            end_percent=kwargs["end_percent"],
            vae=kwargs["vae"],
            clip=kwargs["clip"],
            megapixels=kwargs["ref_megapixels"],
        )
        return io.NodeOutput(m)


NODES = [AnimaRefPPM]
