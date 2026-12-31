"""Phân tích model chỉ bằng header: đọc 8-byte độ dài + JSON, không đụng dữ liệu tensor.
Port gọn từ sd.next (modules/model_probe.py) — fingerprint kiến trúc, dtype, quant, metadata."""
import json
import re
from collections import Counter

SCHEMA_VERSION = 7
MAX_HEADER_BYTES = 16 * 1024 * 1024
STRIP_PREFIXES = ('model.diffusion_model.', 'diffusion_model.', 'net.', 'unet.', 'transformer.')
COMPANION_PREFIXES = ('text_encoders.', 'cond_stage_model.', 'conditioner.', 'first_stage_model.',
                      'text_encoder.', 'text_encoder_2.', 'text_encoder_3.', 'clip.', 'tokenizer.',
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
    ArchFingerprint('wanai-animate', 'Wan 2.2 Animate', (r'^blocks\.\d+\.cross_attn', r'^patch_embedding\.',
                                                         r'^face_adapter\.|^motion_encoder\.|^pose_patch_embedding\.')),
    ArchFingerprint('wanai', 'Wan Video', (r'^blocks\.\d+\.cross_attn', r'^blocks\.\d+\.self_attn',
                                           r'^patch_embedding\.', r'^time_projection\.'),
                    forbidden=(r'^face_adapter\.', r'^motion_encoder\.', r'^pose_patch_embedding\.', r'^llm_adapter\.')),
    ArchFingerprint('anima', 'Anima', (r'^blocks\.\d+\.cross_attn', r'^llm_adapter\.')),
    # MOSS-Image: bản gốc single-stream (layers.N + shared_block_modulation) và bản 2D diffusers/SDNQ
    ArchFingerprint('moss', 'MOSS-Image', (r'^shared_block_modulation\.', r'^layers\.\d+\.')),
    ArchFingerprint('moss', 'MOSS-Image', (r'^block_modulation\.', r'^context_refiner\.\d+\.', r'^transformer_blocks\.\d+\.')),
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
    ('krea', 'krea2'), ('qwen-image-2.1', 'qwen21'), ('qwen', 'qwen'),
    ('wan2.2-animate', 'wanai-animate'), ('wan-animate', 'wanai-animate'), ('wananimate', 'wanai-animate'),
    ('wan', 'wanai'), ('anima', 'anima'),
    ('moss-image', 'moss'), ('moss_image', 'moss'), ('mossimage', 'moss'), ('kromoss', 'moss'),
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
    ('face_adapter', 'wanai-animate'),
    ('motion_encoder', 'wanai-animate'),
    ('pose_patch_embedding', 'wanai-animate'),
    ('shared_block_modulation', 'moss'), ('video_head_modulation', 'moss'), ('block_modulation', 'moss'),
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
    llm_markers = any(('.mlp.gate_proj' in k or '.mlp.down_proj' in k or '.mlp.up_proj' in k
                       or 'embed_tokens' in k or '.DenseReluDense.' in k
                       or '.self_attn.q_proj' in k or '.self_attn.k_proj' in k) for k in inner_keys) \
        or top.get('shared', 0) > 0
    # 'layers.' dùng cho cả DiT (Z-Image/Ernie/Ideogram) lẫn LLM đứng riêng (Llama text-encoder):
    # chỉ coi là lõi diffusion khi có marker attention/ffn kiểu DiT hoặc không giống LLM.
    dit_layers = any(re.search(r'^layers\.\d+\.(attention|self_attention|feed_forward|adaLN)', k)
                     for k in inner_keys)
    diffusion_core = any(k.startswith(('input_blocks', 'double_blocks', 'blocks.',
                                       'transformer_blocks', 'joint_blocks',
                                       'down_blocks', 'up_blocks')) for k in inner_keys) \
        or (any(k.startswith('layers.') for k in inner_keys) and (dit_layers or not llm_markers))
    if not diffusion_core and llm_markers:
        return 'text-encoder'
    return 'model'


# backbone: UNet (SD1.x/SDXL) vs DiT/Transformer (SD3/FLUX/Qwen/Wan/Anima/...)
FAMILY_BACKBONE = {
    'sd': 'unet', 'sdxl': 'unet',
    'sd3': 'dit', 'f1': 'dit', 'f2': 'dit', 'chroma': 'dit', 'qwen': 'dit',
    'qwen21': 'dit', 'krea2': 'dit', 'wanai': 'dit', 'wanai-animate': 'dit', 'anima': 'dit',
    'ernieimage': 'dit', 'zimage': 'dit', 'ltxvideo': 'dit', 'ideogram4': 'dit', 'moss': 'dit',
}
UNET_CORE_MARKERS = ('input_blocks.', 'middle_block.', 'output_blocks.', 'down_blocks.', 'up_blocks.')
DIT_CORE_MARKERS = ('double_blocks.', 'single_transformer_blocks.', 'transformer_blocks.',
                    'joint_blocks.', 'single_blocks.')
DIT_HINT_RE = re.compile(r'(to_q|to_k|to_v|\.qkv|adaln|modulation|context_embedder|time_text_embed|'
                         r'vector_in|txt_in|img_in|proj_out|x_embedder)')


def detect_backbone(core_keys, family=None):
    """Diffusion backbone: 'unet' (SD1.x/SDXL) hay 'dit' (transformer/DiT). None nếu không có lõi."""
    if family in FAMILY_BACKBONE:
        return FAMILY_BACKBONE[family]
    joined = '\n'.join(core_keys)

    def has(markers):
        return any(re.search(rf'^{re.escape(m)}', joined, re.M) for m in markers)

    if has(UNET_CORE_MARKERS):
        return 'unet'
    if has(DIT_CORE_MARKERS):
        return 'dit'
    # blocks./layers. chỉ tính là DiT khi kèm marker attention/embedding của DiT
    if has(('blocks.', 'layers.')) and DIT_HINT_RE.search(joined):
        return 'dit'
    return None


COMPONENT_LABELS = {
    'diffusion': 'Diffusion (UNet/DiT)',
    'text-encoder': 'Text Encoder',
    'vae': 'VAE',
    'other': 'Khác',
}

# tên hiển thị của component diffusion theo kiến trúc
DIFFUSION_DISPLAY = {
    'sd': 'UNet (SD 1.x/2.x)',
    'sdxl': 'UNet (SDXL)',
    'sd3': 'MMDiT (SD3)',
    'f1': 'MMDiT (FLUX.1)',
    'f2': 'DiT (FLUX.2)',
    'chroma': 'DiT (Chroma)',
    'qwen': 'DiT (Qwen-Image)',
    'qwen21': 'DiT (Qwen-Image 2.1)',
    'krea2': 'DiT (Krea 2)',
    'wanai': 'DiT (Wan)',
    'wanai-animate': 'DiT (Wan 2.2 Animate)',
    'anima': 'DiT (Anima)',
    'ernieimage': 'DiT (Ernie Image)',
    'zimage': 'DiT (Z-Image)',
    'ltxvideo': 'DiT (LTX Video)',
    'ideogram4': 'DiT (Ideogram 4)',
    'moss': 'DiT (MOSS-Image)',
}

# tên VAE theo kiến trúc (prefix; số kênh latent được thêm vào sau)
VAE_DISPLAY = {
    'sd': 'VAE (SD 1.x', 'sdxl': 'VAE (SDXL', 'sd3': 'VAE (SD3', 'f1': 'VAE (FLUX.1',
    'f2': 'VAE (FLUX.2', 'chroma': 'VAE (Chroma/FLUX.1', 'qwen': 'VAE (Qwen-Image', 'qwen21': 'VAE (Qwen-Image',
    'krea2': 'VAE (Krea 2', 'anima': 'VAE (Anima/Wan', 'wanai': 'VAE (Wan', 'wanai-animate': 'VAE (Wan',
    'moss': 'VAE (FLUX.2', 'ltxvideo': 'VAE (LTX Video', 'zimage': 'VAE (Z-Image', 'ernieimage': 'VAE (Ernie Image',
    'ideogram4': 'VAE (Ideogram',
}

# tên text-encoder theo tên thư mục/wrapper (ComfyUI text_encoders.<name>, A1111 cond_stage_model.<name>)
TE_NAME_HINTS = {
    'clip_l': 'CLIP-L', 'clip_g': 'CLIP-G', 'clip': 'CLIP',
    't5xxl': 'T5-XXL', 't5_xxl': 'T5-XXL', 't5xl': 'T5-XL', 't5_xl': 'T5-XL',
    't5_base': 'T5-Base', 't5base': 'T5-Base', 't5_small': 'T5-Small',
    'umt5_xxl': 'UMT5-XXL', 'umt5xxl': 'UMT5-XXL', 'umt5': 'UMT5',
    'qwen3_06b': 'Qwen3-0.6B', 'qwen3_6b': 'Qwen3-0.6B', 'qwen3_4b': 'Qwen3-4B', 'qwen3_8b': 'Qwen3-8B',
    'qwen3_vl': 'Qwen3-VL', 'qwen3vl': 'Qwen3-VL', 'qwen2_5_vl': 'Qwen2.5-VL', 'qwen25vl': 'Qwen2.5-VL',
    'qwen': 'Qwen', 'llama': 'LLaMA', 'llama3': 'LLaMA 3', 'mistral': 'Mistral', 'mistral3': 'Mistral 3',
    'gemma': 'Gemma', 'gemma2': 'Gemma 2', 'byt5': 'ByT5', 'mt5': 'mT5', 'bert': 'BERT',
}
TE_HINT_SKIP = ('te', 'te1', 'te2', 'te3', 'text_encoder', 'transformer', 'model', 'text_encoders')

# LLM text-encoder -> họ kiến trúc khi biết family của file
LLM_FAMILY_NAMES = {
    'anima': 'Qwen3', 'krea2': 'Qwen3-VL', 'qwen21': 'Qwen3-VL', 'ideogram4': 'Qwen3-VL',
    'qwen': 'Qwen2.5-VL', 'f2': 'Mistral 3', 'ernieimage': 'Mistral 3', 'zimage': 'Qwen3',
    'moss': 'Qwen3.5',
}
QWEN3_SIZES = (('0.6B', 0.6e9), ('1.7B', 1.7e9), ('4B', 4e9), ('8B', 8e9), ('14B', 14e9), ('32B', 32e9))

DIFFUSION_COMPONENT_PREFIXES = ('model.diffusion_model.', 'diffusion_model.', 'net.', 'unet.', 'transformer.')
VAE_COMPONENT_PREFIXES = ('first_stage_model.', 'vae.', 'vocoder.')

# đuôi adapter LoRA/LoKr/LoHa/DoRA + .weight/.bias — bỏ để lấy module path
_PART_TAIL_RE = re.compile(
    r'(\.(?:alpha|lora_down|lora_up|lora_A|lora_B|hada_w1_a|hada_w1_b|hada_w2_a|hada_w2_b|hada_t1|hada_t2|'
    r'lokr_w1|lokr_w1_a|lokr_w1_b|lokr_w2|lokr_w2_a|lokr_w2_b|lokr_t2|dora_scale|diff|diff_b|lora|scale)'
    r'(?:\.weight)?|\.(?:weight|bias))+$')
# token module kiểu Kohya (gạch dưới) trong LoRA
_LORA_TOKEN_RE = re.compile(
    r'^((?:text_model_encoder_layers|text_model_embeddings|single_transformer_blocks|transformer_blocks|'
    r'double_blocks|input_blocks|output_blocks|down_blocks|up_blocks|middle_block|mid_block|joint_blocks|'
    r'context_refiner|resblocks|text_model|blocks|layers|embed_tokens|patch_embedding|llm_adapter|'
    r'time_embedding|time_embed|label_emb|txt_in|img_in|x_embedder|context_embedder|final_layer|out))'
    r'(?:_(\d+))?')
_LORA_TOKEN_NAMES = {'text_model_encoder_layers': 'encoder.layers', 'text_model_embeddings': 'embeddings'}
_NO_COUNT_PARTS = ('middle_block', 'mid_block')
# module chứa block lặp (đếm số block theo chỉ số) — các module khác như time_embed.0/.2
# chỉ là lớp con, không phải "×2 block".
_INDEXED_CONTAINERS = ('blocks', 'layers', 'input_blocks', 'output_blocks', 'down_blocks', 'up_blocks',
                       'double_blocks', 'single_blocks', 'single_transformer_blocks', 'transformer_blocks',
                       'joint_blocks', 'context_refiner', 'resblocks', 'resnets', 'attentions',
                       'downsamplers', 'upsamplers', 'mid_block', 'middle_block')

# tên text-encoder theo family + role (dùng khi không đọc được cấu trúc — vd LoRA, hoặc file ghép)
FAMILY_TE_NAMES = {
    'sdxl': {'te1': 'CLIP-L (ViT-L/14)', 'te2': 'CLIP-G (ViT-bigG/14)'},
    'sd': {'te1': 'CLIP-L (ViT-L/14)', 'te2': 'CLIP-G (ViT-bigG/14)'},
    'sd3': {'te1': 'CLIP-L (ViT-L/14)', 'te2': 'CLIP-G (ViT-bigG/14)', 'te3': 'T5-XXL'},
    'f1': {'te1': 'CLIP-L (ViT-L/14)', 'te2': 'T5-XXL'},
    'chroma': {'te1': 'T5-XXL'},
}
_KOHYA_ROUTES = (
    ('lora_text_encoder_3_', 'te3', 'text-encoder', 'te3'),
    ('lora_text_encoder_2_', 'te2', 'text-encoder', 'te2'),
    ('lora_text_encoder_', 'te1', 'text-encoder', 'te1'),
    ('lora_unet_', 'diffusion', 'diffusion', 'diffusion'),
    ('lora_te1_', 'te1', 'text-encoder', 'te1'),
    ('lora_te_', 'te1', 'text-encoder', 'te1'),
    ('lora_te2_', 'te2', 'text-encoder', 'te2'),
    ('lora_te3_', 'te3', 'text-encoder', 'te3'),
    ('lora_clip_', 'te1', 'text-encoder', 'te1'),
)


def _count_params(shape):
    n = 1
    if isinstance(shape, (list, tuple)):
        for d in shape:
            try:
                n *= int(d)
            except (TypeError, ValueError):
                pass
    return n


# prefix "diffusion model" trong checkpoint A1111/ComfyUI/Anima — lõi diffusion chắc chắn nhất
DIFFUSION_MODEL_PREFIXES = ('model.diffusion_model.', 'diffusion_model.', 'net.')
# marker ĐẶC TRƯNG của DiT/UNet (không bao giờ xuất hiện trong text-encoder/VAE) — dùng cho
# format diffusers không có prefix wrapper (vd: transformer.double_blocks...)
DIT_SPECIFIC = ('double_blocks', 'single_transformer_blocks', 'joint_blocks', 'transformer_blocks',
                'img_attn', 'txt_attn', 'context_embedder', 'time_text_embed', 'vector_in',
                'txt_in', 'img_in', 'x_embedder', 'proj_out')
UNET_SPECIFIC = ('input_blocks', 'middle_block', 'output_blocks', 'down_blocks', 'up_blocks')


def classify_component(key):
    """Xếp một tensor key (nguyên vẹn) vào nhóm thành phần: diffusion / text-encoder / vae / other."""
    # 0) prefix lõi diffusion — tín hiệu mạnh nhất (model.diffusion_model.* = UNet/DiT + adapter)
    if key.startswith(DIFFUSION_MODEL_PREFIXES):
        return 'diffusion'
    # 1) prefix companion của full checkpoint (raw)
    if key.startswith(('first_stage_model.', 'vae.', 'audio_vae.', 'vocoder.')):
        return 'vae'
    if key.startswith(('text_encoders.', 'cond_stage_model.', 'conditioner.', 'text_encoder.', 'text_encoder_2.',
                       'text_encoder_3.', 'clip.', 'tokenizer.')):
        return 'text-encoder'
    # 2) LoRA target (đặt tên bằng gạch dưới) — gồm cả LoKr/LoHa/DoRA
    if key.startswith('lora_') or key.endswith(LORA_SUFFIXES + ('.lora.weight',)) \
       or '.lora_down.' in key or '.lora_up.' in key or '.lora.down.' in key \
       or '.lora.up.' in key or '.lora_A.' in key or '.lora_B.' in key:
        if re.search(r'lora_(te1|te2|te3|te|text|clip|context)|text_model|text_encoder|cond_stage', key):
            return 'text-encoder'
        return 'diffusion'
    # 3) VAE độc lập (cấu trúc) — PHẢI đứng trước marker UNet vì decoder.up_blocks
    #    của VAE diffusers cũng chứa "up_blocks" (trùng UNET_SPECIFIC).
    inner = strip_key(key)
    if inner.startswith(('encoder.', 'decoder.', 'quant_conv', 'post_quant_conv', 'vq', 'vae')):
        return 'vae'
    # 4) marker đặc trưng DiT/UNet (bắt cả format diffusers không wrapper)
    if any(s in key for s in DIT_SPECIFIC) or any(s in key for s in UNET_SPECIFIC):
        return 'diffusion'
    # 5) text-encoder / LLM độc lập (cấu trúc, dùng lại marker của detect_kind)
    if any(m in inner for m in ('.mlp.gate_proj', '.mlp.down_proj', '.mlp.up_proj', 'embed_tokens',
                                '.DenseReluDense.', 'word_embeddings', 'text_model_encoder_layers',
                                '.shared.weight', 'tokencizer',
                                '.self_attn.q_proj', '.self_attn.k_proj', '.self_attn.v_proj',
                                '.self_attn.o_proj', 'input_layernorm', 'post_attention_layernorm')) \
       or inner.startswith(('shared.', 'text_model.', 'word_embeddings.', 'tokencizer.')):
        return 'text-encoder'
    return 'other'


def _te_bid_for_name(name):
    n = (name or '').lower()
    if n in ('te', 'te1', 'te_1'):
        return 'te1'
    if n in ('te2', 'te_2'):
        return 'te2'
    if n in ('te3', 'te_3'):
        return 'te3'
    return f'te:{n}'


def _route_component(key, kind):
    """Xếp key vào bucket thành phần cụ thể (te1/te2/te3/te:vae/diffusion...) theo prefix.
    Trả (bucket_id, group, role, hint, inner_key) hoặc None (→ dùng fallback theo cấu trúc)."""
    if kind == 'lora':
        for pre, bid, group, role in _KOHYA_ROUTES:
            if key.startswith(pre):
                return bid, group, role, None, key[len(pre):]
    for pre in DIFFUSION_COMPONENT_PREFIXES:
        if key.startswith(pre):
            return 'diffusion', 'diffusion', 'diffusion', None, key[len(pre):]
    if key.startswith('audio_vae.'):
        return 'audio-vae', 'vae', 'audio-vae', 'audio', key[len('audio_vae.'):]
    for pre in VAE_COMPONENT_PREFIXES:
        if key.startswith(pre):
            return 'vae', 'vae', 'vae', None, key[len(pre):]
    m = re.match(r'^conditioner\.embedders\.(\d+)\.', key)
    if m:
        bid = f'te{int(m.group(1)) + 1}'
        return bid, 'text-encoder', bid, None, key[m.end():]
    m = re.match(r'^text_encoders\.([^.]+)\.', key)
    if m:
        name = m.group(1)
        bid = _te_bid_for_name(name)
        return bid, 'text-encoder', bid.split(':')[-1], name, key[m.end():]
    if key.startswith('cond_stage_model.'):
        rest = key[len('cond_stage_model.'):]
        seg, _, tail = rest.partition('.')
        low = seg.lower()
        if low in TE_NAME_HINTS:
            bid = _te_bid_for_name(low)
            return bid, 'text-encoder', bid.split(':')[-1], low, tail
        return 'te1', 'text-encoder', 'te1', None, rest
    m = re.match(r'^text_encoder(_\d)?\.', key)
    if m:
        bid = 'te1' if not m.group(1) else ('te2' if m.group(1) == '_2' else 'te3')
        return bid, 'text-encoder', bid, None, key[m.end():]
    for pre, bid in (('clip.', 'te1'), ('tokenizer.', 'te1')):
        if key.startswith(pre):
            return bid, 'text-encoder', bid, None, key[len(pre):]
    return None


def _fallback_bucket(key, kind, single_core):
    label = classify_component(key)
    if label == 'other':
        if kind in ('text-encoder', 'vae'):
            label = kind
        elif kind == 'model' and single_core:
            label = 'diffusion'
    if label == 'text-encoder':
        return 'te1', 'text-encoder', 'te1', None, key
    if label == 'vae':
        return 'vae', 'vae', 'vae', None, key
    if label == 'diffusion':
        return 'diffusion', 'diffusion', 'diffusion', None, strip_key(key)
    return 'other', 'other', 'other', None, key


def _next_int(segs, i):
    if i < len(segs) and segs[i].isdigit():
        return int(segs[i])
    return None


def _part_and_index(inner, group):
    """Tên nhóm con (module) + chỉ số block (nếu là dãy block lặp) cho 1 tensor key."""
    k = _PART_TAIL_RE.sub('', inner)
    if '.' not in k:  # Kohya/LoRA đặt tên bằng gạch dưới: lora_unet_down_blocks_0_...
        m = _LORA_TOKEN_RE.match(k)
        if m:
            tok = _LORA_TOKEN_NAMES.get(m.group(1), m.group(1))
            idx = int(m.group(2)) if m.group(2) is not None and tok not in _NO_COUNT_PARTS else None
            return tok, idx
        return (k or 'other'), None
    segs = k.split('.')
    if group == 'vae':
        if segs[0] in ('encoder', 'decoder'):
            if len(segs) >= 2:
                name = f'{segs[0]}.{segs[1]}'
                idx = _next_int(segs, 2) if segs[1] in ('down', 'up', 'down_blocks', 'up_blocks') else None
                return name, idx
            return segs[0], None
        return segs[0], None
    if group == 'text-encoder':
        for i, seg in enumerate(segs):
            if seg == 'resblocks':
                return 'resblocks', _next_int(segs, i + 1)
            if seg == 'layers':
                prev = segs[i - 1] if i else ''
                return ('encoder.layers' if prev == 'encoder' else 'layers'), _next_int(segs, i + 1)
            if seg == 'block' and i and segs[i - 1] == 'encoder':
                return 'encoder.block', _next_int(segs, i + 1)
            if seg in ('token_embedding', 'embed_tokens', 'word_embeddings', 'shared', 'wte', 'wpe'):
                return 'embeddings', None
            if seg in ('position_embedding', 'positional_embedding', 'position_ids'):
                return 'position embedding', None
            if seg in ('final_layer_norm', 'ln_final'):
                return 'final norm', None
            if seg in ('logit_scale', 'text_projection', 'visual_projection'):
                return 'projection', None
        if segs[-1] in ('norm', 'ln_final'):
            return 'norm', None
        return segs[0], None
    if group == 'diffusion':
        first = segs[0]
        if first in _INDEXED_CONTAINERS:
            return first, (None if first in _NO_COUNT_PARTS else _next_int(segs, 1))
        # vd llm_adapter.blocks.0.* (Anima) / text_embedder.blocks.0.* (MOSS)
        if len(segs) >= 3 and segs[1] in _INDEXED_CONTAINERS:
            name = f'{first}.{segs[1]}'
            return name, (None if segs[1] in _NO_COUNT_PARTS else _next_int(segs, 2))
        return first, None
    return segs[0], None


def _build_parts(b):
    acc = {}
    for inner, shape in b['items']:
        name, idx = _part_and_index(inner, b['group'])
        p = acc.get(name)
        if p is None:
            p = acc[name] = {'name': name, 'tensors': 0, 'params': 0, '_idx': set()}
        p['tensors'] += 1
        p['params'] += _count_params(shape)
        if idx is not None:
            p['_idx'].add(idx)
    out = []
    for p in acc.values():
        d = {'name': p['name'], 'tensors': p['tensors'], 'params': p['params']}
        if p['_idx']:
            d['count'] = len(p['_idx'])
        out.append(d)
    out.sort(key=lambda x: (-x['params'], -x['tensors'], x['name']))
    return out[:24]


def _find_index_count(keys, pattern):
    mx = -1
    for k in keys:
        m = re.search(pattern, k)
        if m:
            try:
                mx = max(mx, int(m.group(1)))
            except ValueError:
                pass
    return mx + 1 if mx >= 0 else None


def _infer_te(b, family):
    """Đoán loại text encoder (CLIP-L/CLIP-G/T5-XXL/UMT5/Qwen3/LLM...) + chi tiết ẩn/layer/vocab."""
    items = b['items']
    keys = [k for k, _ in items]
    joined = '\n'.join(keys)
    hint = (b.get('hint') or '').lower()
    hidden = vocab = None
    for k, shape in items:
        if len(shape) == 2 and (
                k.endswith('token_embedding.weight') or k.endswith('embed_tokens.weight')
                or k == 'shared.weight' or k.endswith('.shared.weight')
                or k.endswith('word_embeddings.weight')):
            vocab, hidden = int(shape[0]), int(shape[1])
            break
    layers = None

    def detail(with_vocab=True):
        bits = []
        if hidden:
            bits.append(f'hidden {hidden}')
        if layers:
            bits.append(f'{layers} layers')
        if with_vocab and vocab:
            bits.append(f'vocab {vocab}')
        return ' · '.join(bits)

    # --- T5 / UMT5
    if re.search(r'encoder\.block\.\d+\.', joined) or (
            'SelfAttention' in joined and ('wi_0' in joined or 'DenseReluDense' in joined or 'shared.weight' in joined)):
        layers = _find_index_count(keys, r'(?:^|\.)encoder\.block\.(\d+)\.')
        is_umt5 = (vocab is not None and vocab >= 100000) or family in ('wanai', 'wanai-animate') \
            or b['id'].startswith('te:umt5')
        base = 'UMT5' if is_umt5 else 'T5'
        if hidden == 4096:
            size = 'XXL'
        elif hidden == 2048:
            size = 'XL'
        elif hidden == 1024:
            size = 'XL' if is_umt5 else 'Large'
        elif hidden == 768:
            size = 'Base'
        elif hidden == 512:
            size = 'Small'
        else:
            size = None
        return ('umt5' if is_umt5 else 't5'), (f'{base}-{size}' if size else base), detail()

    # --- CLIP: HF CLIPTextModel (text_model.encoder.layers) hoặc OpenCLIP (resblocks + ln_final)
    #     LoRA Kohya: text_model_encoder_layers_0_* / text_model_encoder_layers_0_* (chỉ có layers + rank)
    if 'resblocks' in joined or ('text_model' in joined and (
            'encoder.layers.' in joined or 'encoder_layers_' in joined
            or 'token_embedding' in joined or 'final_layer_norm' in joined)):
        if 'resblocks' in joined:
            layers = _find_index_count(keys, r'(?:^|\.)resblocks\.(\d+)\.') \
                or _find_index_count(keys, r'(?:^|_)resblocks_(\d+)(?:_|$)')
        elif 'encoder.layers.' in joined:
            layers = _find_index_count(keys, r'(?:^|\.)encoder\.layers\.(\d+)\.')
        elif 'encoder_layers_' in joined:
            layers = _find_index_count(keys, r'(?:^|_)encoder_layers_(\d+)(?:_|$)')
        else:
            layers = None
        fam_name = FAMILY_TE_NAMES.get(family, {}).get(b.get('role'))
        if hidden == 768 and layers in (12, None):
            name = 'CLIP-L (ViT-L/14)'
        elif hidden == 1280 and layers in (32, None):
            name = 'CLIP-G (ViT-bigG/14)'
        elif hidden == 1024 and layers in (24, None):
            name = 'CLIP-H (ViT-H/14)'
        elif hidden:
            name = f'CLIP (hidden {hidden})'
        elif layers == 32:
            name = 'CLIP-G (ViT-bigG/14)'
        elif layers == 12:
            name = 'CLIP-L (ViT-L/14)'
        elif fam_name and fam_name.startswith('CLIP'):
            name = fam_name
        elif layers:
            name = f'CLIP ({layers} layers)'
        else:
            name = 'CLIP'
        return 'clip', name, detail()

    # --- LLM text encoder (Qwen2/Qwen3/Llama/Mistral...): self_attn.q_proj + mlp.gate_proj/embed_tokens
    if 'self_attn.q_proj' in joined or 'mlp.gate_proj' in joined or 'mlp.down_proj' in joined:
        layers = _find_index_count(keys, r'(?:^|\.)layers\.(\d+)\.')
        qnorm = 'q_norm' in joined
        has_bias = bool(re.search(r'self_attn\.q_proj\.bias', joined))
        fam_name = LLM_FAMILY_NAMES.get(family)
        if fam_name:
            base = fam_name
            ttype = 'qwen3' if fam_name.startswith('Qwen3') else ('qwen' if fam_name.startswith('Qwen') else 'llm')
        elif qnorm:
            base, ttype = 'Qwen3', 'qwen3'
        elif has_bias:
            base, ttype = 'Qwen2.5', 'qwen2'
        elif any('language_model.' in k for k in keys):
            base, ttype = 'Mistral', 'llm'
        else:
            base, ttype = 'LLaMA', 'llama'
        if base == 'Qwen3' and b['params']:
            for suffix, sz in QWEN3_SIZES:
                if abs(b['params'] - sz) / sz < 0.25:
                    base = f'Qwen3-{suffix}'
                    break
        return ttype, base, detail()

    # --- không nhận dạng được: dùng hint từ tên wrapper nếu có
    if hint and hint not in TE_HINT_SKIP:
        name = TE_NAME_HINTS.get(hint)
        if not name:
            name = ' '.join(TE_NAME_HINTS.get(p, p.upper() if len(p) <= 3 else p.capitalize())
                            for p in re.split(r'[_\-\s]+', hint) if p) or 'Text Encoder'
    else:
        name = 'Text Encoder'
    # --- family + role (vd LoRA SDXL te1/te2, wrapper text_encoders.te1 không có cấu trúc)
    role = b.get('role')
    if name == 'Text Encoder' and role:
        fam_map = FAMILY_TE_NAMES.get(family, {})
        if role in fam_map:
            name = fam_map[role]
        elif family in LLM_FAMILY_NAMES:
            name = LLM_FAMILY_NAMES[family]
    if hidden and not layers:
        layers = _find_index_count(keys, r'(?:^|\.)layers\.(\d+)\.') \
            or _find_index_count(keys, r'(?:^|\.)encoder\.layers\.(\d+)\.')
    if not layers:
        layers = _find_index_count(keys, r'(?:^|_)encoder_layers_(\d+)(?:_|$)') \
            or _find_index_count(keys, r'(?:^|_)resblocks_(\d+)(?:_|$)')
    return 'text-encoder', name, detail()


def _infer_vae(b, family, kind):
    items = b['items']
    latent = None
    is3d = False
    has_enc = has_dec = False
    for k, shape in items:
        if k.startswith('encoder'):
            has_enc = True
        elif k.startswith('decoder'):
            has_dec = True
        if latent is None and k.endswith('decoder.conv_in.weight') and len(shape) in (4, 5):
            latent = int(shape[1]) or None
            is3d = len(shape) == 5
    if latent is None:
        for k, shape in items:
            if k.endswith('encoder.conv_out.weight') and len(shape) in (4, 5) and len(shape) > 1:
                latent = int(shape[1]) // 2 or None
                is3d = len(shape) == 5
                break
    if latent is None:
        for k, shape in items:
            if k.endswith('quant_conv.weight') and len(shape) in (4, 5) and shape and int(shape[0]) % 2 == 0:
                latent = int(shape[0]) // 2 or None
                break
    base = VAE_DISPLAY.get(family)
    if b['id'] == 'audio-vae':
        name = 'Audio VAE'
    elif base:
        name = f'{base}, latent {latent})' if latent else f'{base})'
    elif latent == 4:
        name = 'VAE (SD/SDXL, latent 4)'
    elif latent == 16:
        name = 'VAE (latent 16' + (', 3D)' if is3d else ')')
    elif latent:
        name = f'VAE (latent {latent})'
    else:
        name = 'VAE'
    bits = []
    if latent:
        bits.append(f'latent {latent} ch')
    if is3d:
        bits.append('3D conv')
    if has_enc and has_dec:
        bits.append('encoder + decoder')
    elif has_enc:
        bits.append('encoder only')
    elif has_dec:
        bits.append('decoder only')
    return 'vae', name, ' · '.join(bits)


def _infer_diffusion(b, family, kind, backbone, parts):
    if family in DIFFUSION_DISPLAY:
        name = DIFFUSION_DISPLAY[family]
    elif backbone == 'unet':
        name = 'UNet'
    elif backbone == 'dit':
        name = 'DiT / Transformer'
    else:
        name = 'Diffusion target (LoRA)' if kind == 'lora' else 'Diffusion'
    if backbone == 'unet' or family in ('sd', 'sdxl'):
        ctype = 'unet'
    elif backbone == 'dit' or family in FAMILY_BACKBONE:
        ctype = 'dit'
    else:
        ctype = 'diffusion'
    bits = []
    for p in parts:
        if p.get('count') and p['count'] > 1:
            bits.append(f"{p['name']} ×{p['count']}")
    if kind != 'lora':
        total = b['params'] or 1
        counted = [p['name'] for p in parts if p.get('count') and p['count'] > 1]
        extras = [p['name'] for p in parts
                  if not p.get('count') and p['name'] not in ('blocks', 'layers')
                  and not any(c.startswith(p['name'] + '.') for c in counted)
                  and p['params'] >= total * 0.005]
        bits += extras[:2]
    return ctype, name, ' · '.join(bits[:7])


def _bucket_order(bid):
    if bid == 'diffusion':
        return (0, bid)
    if bid in ('te1', 'te2', 'te3'):
        return (1, int(bid[-1]), bid)
    if bid.startswith('te:'):
        return (2, bid)
    if bid in ('vae', 'audio-vae'):
        return (3, bid)
    if bid.startswith('te'):
        return (1, 9, bid)
    return (4, bid)


def _build_component(b, family, kind, backbone):
    parts = _build_parts(b)
    group = b['group']
    if group == 'diffusion':
        ctype, name, detail = _infer_diffusion(b, family, kind, backbone, parts)
    elif group == 'text-encoder':
        ctype, name, detail = _infer_te(b, family)
    elif group == 'vae':
        ctype, name, detail = _infer_vae(b, family, kind)
    else:
        ctype, name, detail = 'other', COMPONENT_LABELS.get('other', 'Khác'), ''
    return {
        'id': b['id'],
        'component': group,
        'role': b['role'],
        'type': ctype,
        'name': name,
        'detail': detail,
        'tensors': b['tensors'],
        'params': b['params'],
        'dtypes': dict(b['dtypes']),
        'parts': parts,
    }


def detect_components(header, family=None, kind=None, backbone=None):
    """Chia file thành các thành phần cụ thể (diffusion / te1 / te2 / te3 / vae...) kèm
    tên kiến trúc, số tensor/tham số, dtype và breakdown module con (parts)."""
    entries = {k: v for k, v in header.items() if k != '__metadata__' and isinstance(v, dict)}
    if kind is None or family is None:
        file_kind = detect_kind([strip_key(k) for k in entries])
    else:
        file_kind = kind
    # file diffusion-only (vd Anima checkpoint): key lạ vẫn thuộc lõi diffusion
    single_core = file_kind == 'model' and not any(k.startswith(COMPANION_PREFIXES) for k in entries)
    buckets = {}
    for k, v in entries.items():
        routed = _route_component(k, file_kind)
        if routed is None:
            routed = _fallback_bucket(k, file_kind, single_core)
        bid, group, role, hint, inner = routed
        b = buckets.get(bid)
        if b is None:
            b = buckets[bid] = {'id': bid, 'group': group, 'role': role, 'hint': hint or '',
                                'tensors': 0, 'params': 0, 'dtypes': Counter(), 'items': []}
        b['tensors'] += 1
        shape = v.get('shape')
        b['params'] += _count_params(shape)
        dt = v.get('dtype')
        if dt:
            b['dtypes'][dt] += 1
        b['items'].append((inner, shape if isinstance(shape, (list, tuple)) else []))
    return [_build_component(buckets[bid], family, file_kind, backbone)
            for bid in sorted(buckets, key=_bucket_order)]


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
    if re.search(r'layers\.\d+\.proj\.(?:q|k|v|o)\b|video_embedder\.|text_embedder\.blocks\.', joined):
        return 'moss', 0.5, 'key:moss-layers'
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
        same_family = {fp.family for fp in candidates}
        confidence = 1.0 if matched_family and len(same_family) == 1 else (0.7 if matched_family else 0.0)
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
            try:
                n *= int(dim)
            except (TypeError, ValueError):
                n = 0
                break
        if n <= 0:
            continue
        params += n
        if not strip_key(k).startswith(COMPANION_PREFIXES) and v.get('dtype'):
            core_elements[v['dtype']] += n
    inner_keys = [strip_key(k) for k in keys]
    core_keys = [k for k in inner_keys if not k.startswith(COMPANION_PREFIXES)]
    shapes = {k: v.get('shape') for k, v in entries.items()}
    arch = match_arch(keys, metadata, shapes)
    backbone = detect_backbone(core_keys, arch['family']) if arch['kind'] in ('model', 'lora') else None
    components = detect_components(header, arch['family'], arch['kind'], backbone)
    key_dtypes = {strip_key(k): v.get('dtype') for k, v in entries.items()}
    quant = detect_quant(inner_keys, dtypes, 'safetensors', metadata=metadata, key_dtypes=key_dtypes)
    flags = []
    if not metadata:
        flags.append('no_metadata')
    if any(k.startswith(COMPANION_PREFIXES) for k in inner_keys):
        flags.append('companion_bundled')
    if quant['scheme'] == 'comfy_quant':
        flags.append('comfy_marker')
    if arch['family'] == 'wanai' and arch['variant'] is None:
        flags.append('role_ambiguous')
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
        'backbone': backbone,
        'components': components,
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
        'backbone': None, 'components': [],
        'quant': {'scheme': None, 'format': None, 'marked_layers': None, 'source': None},
        'metadata': {}, 'metadata_present': False, 'flags': [flag],
    }


def read_safetensors_header(path):
    """Đọc header thuần: 8-byte độ dài little-endian + JSON. Không đọc dữ liệu tensor."""
    with open(path, 'rb') as f:
        magic = f.read(4)
        if magic == b'GGUF':
            raise ValueError('Đây là file GGUF — mini app hiện chỉ hỗ trợ .safetensors')
        if magic[:2] == b'PK':
            raise ValueError('Đây là file zip/PyTorch (.ckpt?) — mini app chỉ hỗ trợ .safetensors')
        f.seek(0)
        header_len = int.from_bytes(f.read(8), 'little')
        if header_len <= 0 or header_len > MAX_HEADER_BYTES:
            raise ValueError(f'header length bất thường: {header_len} (không phải safetensors?)')
        raw = f.read(header_len)
        if len(raw) < header_len:
            raise ValueError(f'header bị cụt: chỉ đọc được {len(raw)}/{header_len} byte')
        try:
            header = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f'header JSON không hợp lệ: {e}')
        if not isinstance(header, dict):
            raise ValueError('header safetensors không hợp lệ (JSON không phải object)')
        return header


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
        result = analyze_header(header)
    except Exception as e:
        return error_result(str(e), 'corrupt_header')
    if with_marker and result['quant']['scheme'] == 'comfy_quant':
        fmt = comfy_marker_format(path)
        if fmt:
            result['quant']['format'] = fmt
            result['quant']['source'] = 'marker'
    return result
