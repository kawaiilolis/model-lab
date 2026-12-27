"""Phân tích model chỉ bằng header: đọc 8-byte độ dài + JSON, không đụng dữ liệu tensor.
Port gọn từ sd.next (modules/model_probe.py) — fingerprint kiến trúc, dtype, quant, metadata."""
import json
import re
from collections import Counter

SCHEMA_VERSION = 5
MAX_HEADER_BYTES = 16 * 1024 * 1024
STRIP_PREFIXES = ('model.diffusion_model.', 'diffusion_model.', 'net.')
COMPANION_PREFIXES = ('text_encoders.', 'cond_stage_model.', 'conditioner.', 'first_stage_model.',
                      'vae.', 'vocoder.', 'audio_vae.')
LORA_SUFFIXES = ('.lora_down.weight', '.lora_up.weight', '.lora_A.weight', '.lora_B.weight',
                 '.hada_w1_a', '.lokr_w1', '.lokr_w2', '.dora_scale', '.diff', '.diff_b')


class ArchFingerprint:
    def __init__(self, family, display, required, forbidden=(), weight=1):
        self.family = family
        self.display = display
        self.required = required
        self.forbidden = forbidden
        self.weight = weight


FINGERPRINTS = (
    ArchFingerprint('sdxl', 'Stable Diffusion XL', (r'^input_blocks\.', r'^middle_block\.', r'^label_emb\.')),
    ArchFingerprint('sd', 'Stable Diffusion 1.x/2.x', (r'^input_blocks\.', r'^middle_block\.'), forbidden=(r'^label_emb\.',)),
    ArchFingerprint('sd3', 'Stable Diffusion 3', (r'^joint_blocks\.', r'^context_embedder\.')),
    ArchFingerprint('f1', 'FLUX.1', (r'^double_blocks\.\d+\.img_attn', r'^vector_in\.'),
                    forbidden=(r'^distilled_guidance_layer\.', r'stream_modulation')),
    ArchFingerprint('chroma', 'Chroma', (r'^double_blocks\.\d+\.img_attn', r'^distilled_guidance_layer\.')),
    ArchFingerprint('f2', 'FLUX.2', (r'^double_blocks\.\d+\.img_attn', r'stream_modulation'), forbidden=(r'^vector_in\.',)),
    ArchFingerprint('qwen21', 'Qwen Image 2.1', (r'^transformer_blocks\.\d+\.img_mlp\.gate_layer', r'^modulation\.')),
    ArchFingerprint('qwen', 'Qwen Image', (r'^transformer_blocks\.\d+\.img_mlp', r'^time_text_embed\.'),
                       forbidden=(r'audio_attn', r'^modulation\.')),
    ArchFingerprint('krea2', 'Krea 2', (r'^blocks\.\d+\.attn', r'^txtfusion\.')),
    ArchFingerprint('wanai', 'Wan Video', (r'^blocks\.\d+\.cross_attn', r'^blocks\.\d+\.self_attn',
                                           r'^patch_embedding\.', r'^time_projection\.'),
                    forbidden=(r'^face_adapter\.', r'^motion_encoder\.', r'^pose_patch_embedding\.', r'^llm_adapter\.')),
    ArchFingerprint('anima', 'Anima', (r'^blocks\.\d+\.cross_attn', r'^llm_adapter\.')),
    ArchFingerprint('ernieimage', 'Ernie Image', (r'^layers\.\d+\.self_attention', r'^adaLN_sa_ln|^final_norm\.')),
    ArchFingerprint('zimage', 'Z-Image', (r'^layers\.\d+\.attention', r'^noise_refiner\.', r'^cap_embedder\.')),
    ArchFingerprint('ltxvideo', 'LTX Video', (r'^transformer_blocks\.\d+\.attn1', r'^adaln_single\.|^vocoder\.')),
    ArchFingerprint('ideogram4', 'Ideogram 4', (r'^layers\.\d+\.attention\.(qkv|o)\.', r'^adaln_proj\.|^t_embedding\.')),
)

FAMILY_NAME_HINTS = (
    ('stable-diffusion-xl', 'sdxl'), ('sdxl', 'sdxl'), ('sd_xl', 'sdxl'),
    ('animagine', 'sdxl'), ('pony', 'sdxl'), ('illustrious', 'sdxl'), ('noobai', 'sdxl'),
    ('stable-diffusion-3', 'sd3'), ('sd3', 'sd3'),
    ('stable-diffusion-v1', 'sd'), ('sd-v1', 'sd'), ('sd_v1', 'sd'), ('sd15', 'sd'), ('sd1.5', 'sd'), ('sd2', 'sd'),
    ('flux.2', 'f2'), ('flux2', 'f2'), ('klein', 'f2'), ('chroma', 'chroma'), ('flux', 'f1'),
    ('krea', 'krea2'), ('qwen-image-2.1', 'qwen21'), ('qwen', 'qwen'), ('wan', 'wanai'), ('anima', 'anima'),
    ('ideogram', 'ideogram4'), ('z-image', 'zimage'), ('zimage', 'zimage'),
    ('ernie', 'ernieimage'), ('ltx', 'ltxvideo'),
)

LORA_KEY_HINTS = (
    ('txtfusion', 'krea2'),
    ('distilled_guidance', 'chroma'),
    ('stream_modulation', 'f2'),
    ('double_blocks', 'f1'),
    ('joint_blocks', 'sd3'),
    ('llm_adapter', 'anima'),
    ('cross_attn', 'wanai'),
    ('gate_layer', 'qwen21'),
    ('img_mlp', 'qwen'),
    ('noise_refiner', 'zimage'),
    ('context_refiner', 'zimage'),
    ('single_transformer_blocks', 'f1'),
    ('transformer_blocks', 'qwen'),
)

LORA_META_KEYS = ('ss_base_model_version', 'modelspec.architecture', 'ss_sd_model_name')
FAMILY_DISPLAY = {fp.family: fp.display for fp in FINGERPRINTS}

ROLE_WORDS = {
    'wanai': (('high-noise', ('high noise',)), ('low-noise', ('low noise',))),
    'ideogram4': (('uncond', ('uncond', 'unconditional')),),
}

COMFY_QUANT_DTYPE_FORMATS = {'I8': 'int8_tensorwise', 'F8_E4M3': 'float8_e4m3fn', 'U8': 'nvfp4'}
DTYPE_PRECISION_TOKENS = {'F32': 'fp32', 'F16': 'fp16', 'BF16': 'bf16', 'F8_E4M3': 'fp8_e4m3fn', 'F8_E5M2': 'fp8_e5m2'}


def strip_key(key):
    for prefix in STRIP_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def split_words(text):
    text = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', text or '')
    return re.sub(r'[^a-zA-Z0-9]+', ' ', text).lower()


def family_from_text(text):
    compact = (text or '').lower().replace(' ', '')
    for hint, family in FAMILY_NAME_HINTS:
        if hint in compact:
            return family
    return None


def detect_kind(inner_keys):
    if any(k.endswith(LORA_SUFFIXES) or '.lora_down.' in k or '.lora_up.' in k or '.lora.down.' in k
           or '.lora.up.' in k or '.lora_A.' in k or '.lora_B.' in k for k in inner_keys):
        return 'lora'
    top = Counter(k.split('.')[0] for k in inner_keys)
    total = sum(top.values())
    vae_keys = top.get('encoder', 0) + top.get('decoder', 0) + top.get('quant_conv', 0) + top.get('post_quant_conv', 0)
    if total > 0 and top.get('decoder', 0) > 0 and vae_keys > total * 0.9:
        return 'vae'
    diffusion_core = any(k.startswith(('input_blocks', 'double_blocks', 'blocks.', 'layers.',
                                       'transformer_blocks', 'joint_blocks')) for k in inner_keys)
    llm_markers = any(('.mlp.gate_proj' in k or 'embed_tokens' in k or '.DenseReluDense.' in k) for k in inner_keys) \
        or top.get('shared', 0) > 0
    if not diffusion_core and llm_markers:
        return 'text-encoder'
    return 'model'


def lora_context_dim(shapes):
    for k, shape in (shapes or {}).items():
        if 'attn2' in k and 'to_k' in k and ('lora_down' in k or '.lora.down.' in k or 'lora_A' in k):
            if isinstance(shape, (list, tuple)) and len(shape) == 2:
                return int(shape[1])
    return None


def match_lora_base(core_keys, metadata, shapes=None):
    def unet_split(family, confidence, marker):
        dim = lora_context_dim(shapes)
        if dim is not None:
            return ('sdxl' if dim >= 2048 else 'sd'), 0.8, f'shape:context-dim={dim}'
        return family, confidence, marker

    for key in LORA_META_KEYS:
        family = family_from_text(str((metadata or {}).get(key, '')))
        if family is not None:
            if family in ('sd', 'sdxl'):
                return unet_split(family, 0.9, f'metadata:{key}')
            return family, 0.9, f'metadata:{key}'
    joined = '\n'.join(core_keys)
    for hint, family in LORA_KEY_HINTS:
        if hint in joined:
            return family, 0.5, f'key:{hint}'
    if re.search(r'blocks\.\d+\.attn\.', joined) and 'self_attn' not in joined:
        return 'krea2', 0.5, 'key:blocks.attn'
    if 'input_blocks' in joined or 'down_blocks' in joined:
        return unet_split('sdxl' if 'te2' in joined else 'sd', 0.5, 'key:unet-blocks')
    return None


def match_arch(keys, metadata, shapes=None):
    inner = [strip_key(k) for k in keys]
    core = [k for k in inner if not k.startswith(COMPANION_PREFIXES)]
    prefixes = {k[:len(k) - len(strip_key(k))] for k in keys if k != strip_key(k)}
    kind = detect_kind(core)
    matched_family = None
    matched_markers = []
    candidates = []
    confidence = 0.0
    if kind == 'model':
        for fp in FINGERPRINTS:
            hits = [pat for pat in fp.required if any(re.search(pat, k) for k in core)]
            if len(hits) < len(fp.required):
                continue
            if any(any(re.search(pat, k) for k in core) for pat in fp.forbidden):
                continue
            candidates.append(fp)
            if matched_family is None:
                matched_family = fp.family
                matched_markers = hits
        confidence = 1.0 if matched_family and len(candidates) == 1 else (0.7 if matched_family else 0.0)
    elif kind == 'lora':
        resolved = match_lora_base(core, metadata, shapes)
        if resolved is not None:
            matched_family, confidence, marker = resolved
            matched_markers = [marker]
    variant = None
    if matched_family is not None and metadata:
        meta_text = split_words(' '.join(str(v) for v in metadata.values() if isinstance(v, str)))
        for suffix, words in ROLE_WORDS.get(matched_family, ()):
            if any(re.search(rf'\b{w}\b', meta_text) for w in words):
                variant = suffix
                break
    return {
        'kind': kind,
        'family': matched_family or 'unknown',
        'display': FAMILY_DISPLAY.get(matched_family, 'Unknown') if matched_family else 'Unknown',
        'confidence': confidence,
        'variant': variant,
        'detected_prefix': sorted(prefixes)[0] if prefixes else '',
        'matched_markers': matched_markers,
        'candidates': [{'family': fp.family, 'display': fp.display} for fp in candidates],
    }


def detect_quant(keys, dtypes, container, metadata=None, key_dtypes=None):
    quant_metadata = (metadata or {}).get('_quantization_metadata')
    if quant_metadata:
        try:
            layers = (json.loads(quant_metadata) if isinstance(quant_metadata, str) else quant_metadata).get('layers') or {}
        except Exception:
            layers = {}
        formats = Counter(entry.get('format') for entry in layers.values() if isinstance(entry, dict) and entry.get('format'))
        if formats:
            return {'scheme': 'comfy_quant', 'format': formats.most_common(1)[0][0], 'marked_layers': len(layers), 'source': 'header'}
    comfy = [k for k in keys if k.endswith('.comfy_quant')]
    if comfy:
        weight_dtypes = Counter()
        for marker in comfy:
            dtype = (key_dtypes or {}).get(f"{marker[:-len('.comfy_quant')]}.weight")
            if dtype:
                weight_dtypes[dtype] += 1
        dominant = weight_dtypes.most_common(1)[0][0] if weight_dtypes else None
        return {'scheme': 'comfy_quant', 'format': COMFY_QUANT_DTYPE_FORMATS.get(dominant), 'marked_layers': len(comfy), 'source': 'weight-dtype'}
    has_fp8 = dtypes.get('F8_E4M3', 0) + dtypes.get('F8_E5M2', 0) > 0
    has_scales = any(k.endswith(('scaled_fp8', '.scale_weight', '.scale_input', '.weight_scale')) for k in keys)
    if has_fp8 and has_scales:
        return {'scheme': 'scaled_fp8', 'format': 'float8_e4m3fn' if dtypes.get('F8_E4M3') else 'float8_e5m2',
                'marked_layers': None, 'source': 'marker'}
    return {'scheme': None, 'format': None, 'marked_layers': None, 'source': None}


def analyze_header(header):
    metadata = header.get('__metadata__') or {}
    entries = {k: v for k, v in header.items() if k != '__metadata__' and isinstance(v, dict)}
    keys = list(entries)
    dtypes = Counter(v.get('dtype') for v in entries.values() if v.get('dtype'))
    params = 0
    core_elements = Counter()
    for k, v in entries.items():
        shape = v.get('shape')
        if not isinstance(shape, (list, tuple)) or k.endswith('.comfy_quant'):
            continue
        n = 1
        for dim in shape:
            n *= int(dim)
        params += n
        if not strip_key(k).startswith(COMPANION_PREFIXES) and v.get('dtype'):
            core_elements[v['dtype']] += n
    inner_keys = [strip_key(k) for k in keys]
    shapes = {k: v.get('shape') for k, v in entries.items()}
    arch = match_arch(keys, metadata, shapes)
    key_dtypes = {strip_key(k): v.get('dtype') for k, v in entries.items()}
    quant = detect_quant(inner_keys, dtypes, 'safetensors', metadata=metadata, key_dtypes=key_dtypes)
    flags = []
    if not metadata:
        flags.append('no_metadata')
    if any(k.startswith(COMPANION_PREFIXES) for k in inner_keys):
        flags.append('companion_bundled')
    if quant['scheme'] == 'comfy_quant':
        flags.append('comfy_marker')
    if arch['kind'] == 'lora' and 0 < arch['confidence'] < 0.9:
        flags.append('lora_base_inferred')
    return {
        'schema': SCHEMA_VERSION,
        'ok': True,
        'error': None,
        'container': 'safetensors',
        'tensors': len(keys),
        'params': params,
        'dtypes': dict(dtypes),
        'dominant_dtype': core_elements.most_common(1)[0][0] if core_elements
                          else (dtypes.most_common(1)[0][0] if dtypes else None),
        'arch': arch,
        'quant': quant,
        'metadata': metadata,
        'metadata_present': bool(metadata),
        'flags': flags,
    }


def error_result(error, flag='unreadable'):
    return {
        'schema': SCHEMA_VERSION, 'ok': False, 'error': error, 'container': 'safetensors',
        'tensors': 0, 'params': 0, 'dtypes': {}, 'dominant_dtype': None,
        'arch': {'kind': 'unknown', 'family': 'unknown', 'display': 'Unknown', 'confidence': 0.0,
                 'variant': None, 'detected_prefix': '', 'matched_markers': [], 'candidates': []},
        'quant': {'scheme': None, 'format': None, 'marked_layers': None, 'source': None},
        'metadata': {}, 'metadata_present': False, 'flags': [flag],
    }


def read_safetensors_header(path):
    """Đọc header thuần: 8-byte độ dài little-endian + JSON. Không đọc dữ liệu tensor."""
    with open(path, 'rb') as f:
        magic = f.read(4)
        if magic == b'GGUF':
            raise ValueError('Đây là file GGUF — mini app hiện chỉ hỗ trợ .safetensors')
        f.seek(0)
        header_len = int.from_bytes(f.read(8), 'little')
        if header_len <= 0 or header_len > MAX_HEADER_BYTES:
            raise ValueError(f'header length bất thường: {header_len} (không phải safetensors?)')
        return json.loads(f.read(header_len).decode('utf-8'))


def comfy_marker_format(path):
    """Format comfy_quant chính xác từ bytes của marker tensor đầu tiên (chỉ làm được với file cục bộ)."""
    try:
        with open(path, 'rb') as f:
            header_len = int.from_bytes(f.read(8), 'little')
            if header_len <= 0 or header_len > MAX_HEADER_BYTES:
                return None
            header = json.loads(f.read(header_len).decode('utf-8'))
            for k, v in header.items():
                if k == '__metadata__' or not k.endswith('.comfy_quant') or not isinstance(v, dict):
                    continue
                start, end = v.get('data_offsets', (0, 0))
                if end <= start or end - start > 4096:
                    return None
                f.seek(8 + header_len + start)
                fmt = json.loads(f.read(end - start).decode('utf-8')).get('format')
                return str(fmt) if fmt else None
    except Exception:
        return None
    return None


def probe_safetensors_file(path, with_marker=True):
    try:
        header = read_safetensors_header(path)
    except Exception as e:
        return error_result(str(e), 'corrupt_header')
    result = analyze_header(header)
    if with_marker and result['quant']['scheme'] == 'comfy_quant':
        fmt = comfy_marker_format(path)
        if fmt:
            result['quant']['format'] = fmt
            result['quant']['source'] = 'marker'
    return result
