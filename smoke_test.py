"""Smoke test cho Model Lab — offline, chỉ dùng standard library.

Chạy:  python smoke_test.py
"""
import hashlib
import json
import os
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import app
import model_probe


def make_safetensors(header_dict, body=b''):
    raw = json.dumps(header_dict).encode('utf-8')
    return struct.pack('<Q', len(raw)) + raw + body


def synth_header(keys, dtype='BF16', meta=None, i8_quant=False, shapes=None):
    hdr = {}
    off = 0
    for k in keys:
        if k.endswith('.comfy_quant'):
            blob = b'{"format":"float8_e4m3fn"}'
            hdr[k] = {'dtype': 'U8', 'shape': [len(blob)], 'data_offsets': [off, off + len(blob)]}
            off += len(blob)
        else:
            dt = 'I8' if (i8_quant and k.endswith('.weight')) else dtype
            shape = list((shapes or {}).get(k, [4, 4]))
            n = 1
            for d in shape:
                n *= d
            size = n * (2 if dt in ('F16', 'BF16', 'I16') else 1)
            hdr[k] = {'dtype': dt, 'shape': shape, 'data_offsets': [off, off + size]}
            off += size
    if meta:
        hdr['__metadata__'] = meta
    return hdr


class FakeRemoteServer:
    """Server giả lập CDN hỗ trợ Range để test peek_header_remote không cần mạng."""

    def __init__(self, payload, content_type='application/octet-stream', range_ok=True):
        data = payload
        ctype = content_type
        use_range = range_ok

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                rng = self.headers.get('Range')
                if use_range and rng and rng.startswith('bytes=') and rng.split(',')[0].strip().endswith('-'):
                    a, b = rng[len('bytes='):].split(',')[0].strip().split('-')
                    a = int(a)
                    b = int(b) if b else len(data) - 1
                    b = min(b, len(data) - 1)
                    chunk = data[a:b + 1]
                    self.send_response(206)
                    self.send_header('Content-Type', ctype)
                    self.send_header('Content-Range', f'bytes {a}-{b}/{len(data)}')
                    self.send_header('Content-Length', str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header('Content-Type', ctype)
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f'http://127.0.0.1:{self.port}/model.safetensors'

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class ProbeTests(unittest.TestCase):
    def test_families_and_backbone(self):
        cases = [
            ('f1', 'dit', ['double_blocks.0.img_attn.qkv.weight', 'vector_in.weight']),
            ('f2', 'dit', ['double_blocks.0.img_attn.qkv.weight', 'stream_modulation.weight']),
            ('chroma', 'dit', ['double_blocks.0.img_attn.qkv.weight', 'distilled_guidance_layer.weight']),
            ('sdxl', 'unet', ['input_blocks.0.weight', 'middle_block.weight', 'label_emb.weight']),
            ('sd', 'unet', ['input_blocks.0.weight', 'middle_block.weight']),
            ('sd3', 'dit', ['joint_blocks.0.weight', 'context_embedder.weight']),
            ('qwen', 'dit', ['transformer_blocks.0.img_mlp.weight', 'time_text_embed.weight']),
            ('wanai', 'dit', ['blocks.0.cross_attn.q.weight', 'blocks.0.self_attn.q.weight',
                              'patch_embedding.weight', 'time_projection.weight']),
            ('wanai-animate', 'dit', ['blocks.0.cross_attn.q.weight', 'patch_embedding.weight', 'face_adapter.weight']),
            ('anima', 'dit', ['blocks.0.cross_attn.q.weight', 'llm_adapter.weight']),
            ('zimage', 'dit', ['layers.0.attention.qkv.weight', 'noise_refiner.weight', 'cap_embedder.weight']),
            ('ernieimage', 'dit', ['layers.0.self_attention.qkv.weight', 'final_norm.weight']),
            ('krea2', 'dit', ['blocks.0.attn.wq.weight', 'txtfusion.weight']),
        ]
        for family, backbone, keys in cases:
            r = model_probe.analyze_header(synth_header(keys))
            self.assertTrue(r['ok'])
            self.assertEqual(r['arch']['kind'], 'model', family)
            self.assertEqual(r['arch']['family'], family, family)
            self.assertEqual(r['backbone'], backbone, family)

    def test_variant_flag(self):
        keys = ['blocks.0.cross_attn.q.weight', 'blocks.0.self_attn.q.weight',
                'patch_embedding.weight', 'time_projection.weight']
        r = model_probe.analyze_header(synth_header(keys, meta={'note': 'high noise expert'}))
        self.assertEqual(r['arch']['variant'], 'high-noise')
        self.assertNotIn('role_ambiguous', r['flags'])
        r2 = model_probe.analyze_header(synth_header(keys, meta={'note': 'wan'}))
        self.assertIsNone(r2['arch']['variant'])
        self.assertIn('role_ambiguous', r2['flags'])

    def test_components_standalone_te_and_vae(self):
        te_keys = ['embed_tokens.weight', 'norm.weight'] + [
            f'layers.{i}.{s}' for i in range(2) for s in (
                'input_layernorm.weight', 'mlp.down_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight',
                'post_attention_layernorm.weight', 'self_attn.k_norm.weight', 'self_attn.k_proj.weight',
                'self_attn.o_proj.weight', 'self_attn.q_norm.weight', 'self_attn.q_proj.weight', 'self_attn.v_proj.weight')]
        r = model_probe.analyze_header(synth_header(te_keys))
        self.assertEqual(r['arch']['kind'], 'text-encoder')
        self.assertEqual({c['component']: c['tensors'] for c in r['components']}, {'text-encoder': len(te_keys)})

        vae_keys = ['encoder.down_blocks.0.weight', 'decoder.up_blocks.0.resnets.0.conv1.weight',
                    'quant_conv.weight', 'post_quant_conv.weight']
        r = model_probe.analyze_header(synth_header(vae_keys))
        self.assertEqual(r['arch']['kind'], 'vae')
        self.assertEqual({c['component']: c['tensors'] for c in r['components']}, {'vae': len(vae_keys)})

    def test_lora_components_and_base(self):
        keys = ['lora_unet_down_blocks_0_attn.lora_down.weight', 'lora_unet_down_blocks_0_attn.lora_up.weight',
                'lora_unet_down_blocks_0_attn.hada_w1_a', 'lora_te1_text_model_x.lora_down.weight']
        r = model_probe.analyze_header(synth_header(keys))
        self.assertEqual(r['arch']['kind'], 'lora')
        comps = {c['component']: c['tensors'] for c in r['components']}
        self.assertEqual(comps, {'diffusion': 3, 'text-encoder': 1})
        r2 = model_probe.analyze_header(synth_header(keys, meta={'ss_base_model_version': 'sdxl_base_v1-0'}))
        self.assertEqual(r2['arch']['family'], 'sdxl')
        self.assertEqual(r2['backbone'], 'unet')

    def test_components_sdxl_split_and_parts(self):
        keys = [
            # UNet: 2 input/output blocks, out/time_embed chỉ là lớp con (không được đếm ×2)
            'model.diffusion_model.input_blocks.0.0.weight',
            'model.diffusion_model.input_blocks.1.0.weight',
            'model.diffusion_model.middle_block.0.weight',
            'model.diffusion_model.output_blocks.0.0.weight',
            'model.diffusion_model.output_blocks.1.0.weight',
            'model.diffusion_model.label_emb.0.0.weight',
            'model.diffusion_model.time_embed.0.weight',
            'model.diffusion_model.time_embed.2.weight',
            'model.diffusion_model.out.0.weight',
            'model.diffusion_model.out.2.weight',
            # TE0: CLIP-L (hidden 768, 12 layers)
            'conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight',
            'conditioner.embedders.0.transformer.text_model.encoder.layers.0.layer_norm1.weight',
            'conditioner.embedders.0.transformer.text_model.encoder.layers.11.layer_norm1.weight',
            # TE1: OpenCLIP bigG (hidden 1280, 32 resblocks)
            'conditioner.embedders.1.model.token_embedding.weight',
            'conditioner.embedders.1.model.transformer.resblocks.31.attn.in_proj_weight',
            # VAE
            'first_stage_model.encoder.conv_in.weight',
            'first_stage_model.encoder.down.0.block.0.conv1.weight',
            'first_stage_model.decoder.conv_in.weight',
            'first_stage_model.decoder.up.0.block.0.conv1.weight',
            'first_stage_model.quant_conv.weight',
            'first_stage_model.post_quant_conv.weight',
        ]
        shapes = {
            'conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight': [49408, 768],
            'conditioner.embedders.1.model.token_embedding.weight': [49408, 1280],
            'first_stage_model.decoder.conv_in.weight': [512, 4, 3, 3],
            'first_stage_model.quant_conv.weight': [8, 4, 1, 1],
        }
        r = model_probe.analyze_header(synth_header(keys, shapes=shapes))
        self.assertEqual(r['arch']['family'], 'sdxl')
        comps = {c['id']: c for c in r['components']}
        self.assertEqual(list(comps), ['diffusion', 'te1', 'te2', 'vae'])
        self.assertEqual(comps['diffusion']['name'], 'UNet (SDXL)')
        self.assertEqual(comps['te1']['name'], 'CLIP-L (ViT-L/14)')
        self.assertIn('hidden 768', comps['te1']['detail'])
        self.assertEqual(comps['te2']['name'], 'CLIP-G (ViT-bigG/14)')
        self.assertIn('hidden 1280', comps['te2']['detail'])
        self.assertEqual(comps['vae']['name'], 'VAE (SDXL, latent 4)')
        self.assertEqual(comps['te1']['tensors'], 3)
        self.assertEqual(comps['diffusion']['dtypes'], {'BF16': 10})
        # parts breakdown
        dparts = {p['name']: p for p in comps['diffusion']['parts']}
        self.assertEqual(dparts['input_blocks']['count'], 2)
        self.assertEqual(dparts['output_blocks']['count'], 2)
        self.assertNotIn('count', dparts['time_embed'])
        self.assertNotIn('count', dparts['out'])
        self.assertEqual(dparts['middle_block']['tensors'], 1)
        vparts = {p['name']: p for p in comps['vae']['parts']}
        self.assertEqual(vparts['encoder.down']['count'], 1)
        self.assertEqual(vparts['quant_conv']['tensors'], 1)
        self.assertEqual(vparts['post_quant_conv']['tensors'], 1)
        tparts = {p['name']: p for p in comps['te1']['parts']}
        self.assertEqual(tparts['embeddings']['tensors'], 1)
        self.assertEqual(tparts['encoder.layers']['count'], 2)

    def test_components_anima_breakdown(self):
        keys = [
            'model.diffusion_model.blocks.0.cross_attn.q.weight',
            'model.diffusion_model.blocks.1.cross_attn.q.weight',
            'model.diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.weight',
            'model.diffusion_model.llm_adapter.blocks.1.self_attn.q_proj.weight',
            'model.diffusion_model.llm_adapter.embed.weight',
            'model.diffusion_model.llm_adapter.norm.weight',
            'model.diffusion_model.final_layer.linear.weight',
            'model.diffusion_model.t_embedder.1.linear_1.weight',
            'model.diffusion_model.t_embedder.1.linear_2.weight',
            'model.diffusion_model.t_embedding_norm.weight',
            'model.diffusion_model.x_embedder.proj.1.weight',
        ]
        r = model_probe.analyze_header(synth_header(keys))
        self.assertEqual(r['arch']['family'], 'anima')
        self.assertEqual(r['backbone'], 'dit')
        self.assertEqual(len(r['components']), 1)  # single-file: vẫn breakdown module con
        c = r['components'][0]
        self.assertEqual((c['id'], c['name'], c['type']), ('diffusion', 'DiT (Anima)', 'dit'))
        self.assertEqual(c['tensors'], len(keys))
        parts = {p['name']: p for p in c['parts']}
        self.assertEqual(parts['blocks']['count'], 2)
        self.assertEqual(parts['llm_adapter.blocks']['count'], 2)
        self.assertEqual(parts['llm_adapter']['tensors'], 2)
        self.assertEqual(parts['t_embedder']['tensors'], 2)
        self.assertNotIn('count', parts['t_embedder'])
        self.assertIn('blocks ×2', c['detail'])
        self.assertIn('llm_adapter.blocks ×2', c['detail'])

    def test_components_moss_fingerprint_and_parts(self):
        # layout gốc (single-stream DiT: layers.N.proj.* + shared_block_modulation)
        orig = [
            'model.diffusion_model.video_embedder.weight',
            'model.diffusion_model.text_embedder.proj.weight',
            'model.diffusion_model.text_embedder.blocks.0.weight',
            'model.diffusion_model.text_embedder.blocks.1.weight',
            'model.diffusion_model.shared_block_modulation.weight',
            'model.diffusion_model.layers.0.proj.q.weight',
            'model.diffusion_model.layers.0.proj.k.weight',
            'model.diffusion_model.layers.1.proj.q.weight',
            'model.diffusion_model.final_linear_video.weight',
            'model.diffusion_model.video_head_modulation.weight',
        ]
        r = model_probe.analyze_header(synth_header(orig))
        self.assertEqual(r['arch']['kind'], 'model')
        self.assertEqual(r['arch']['family'], 'moss')
        self.assertEqual(r['arch']['display'], 'MOSS-Image')
        self.assertEqual(r['backbone'], 'dit')
        c = r['components'][0]
        self.assertEqual(c['name'], 'DiT (MOSS-Image)')
        parts = {p['name']: p for p in c['parts']}
        self.assertEqual(parts['layers']['count'], 2)
        self.assertEqual(parts['text_embedder.blocks']['count'], 2)
        self.assertEqual(parts['video_embedder']['tensors'], 1)
        self.assertEqual(parts['final_linear_video']['tensors'], 1)
        # layout diffusers 2D (transformer_blocks + context_refiner + block_modulation)
        diff = [
            'x_embedder.weight', 'context_embedder.weight', 'block_modulation.weight',
            'context_refiner.0.weight', 'context_refiner.1.weight',
            'transformer_blocks.0.attn.to_q.weight', 'transformer_blocks.1.attn.to_q.weight',
            'norm_out.weight', 'proj_out.weight',
        ]
        r2 = model_probe.analyze_header(synth_header(diff))
        self.assertEqual(r2['arch']['family'], 'moss')
        c2 = r2['components'][0]
        self.assertEqual(c2['name'], 'DiT (MOSS-Image)')
        parts2 = {p['name']: p for p in c2['parts']}
        self.assertEqual(parts2['transformer_blocks']['count'], 2)
        self.assertEqual(parts2['context_refiner']['count'], 2)
        self.assertEqual(parts2['x_embedder']['tensors'], 1)

    def test_components_lora_te_split_and_moss(self):
        keys = [
            'lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight',
            'lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_up.weight',
            'lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight',
            'lora_unet_input_blocks_0_0_proj_in.lora_down.weight',
            'lora_unet_output_blocks_0_0_proj_out.lora_down.weight',
            'lora_unet_middle_block_0_proj_in.lora_down.weight',
        ]
        meta = {'ss_base_model_version': 'sdxl_base_v1-0'}
        r = model_probe.analyze_header(synth_header(keys, meta=meta))
        comps = {c['id']: c for c in r['components']}
        self.assertEqual(list(comps), ['diffusion', 'te1', 'te2'])
        self.assertEqual(comps['te1']['name'], 'CLIP-L (ViT-L/14)')
        self.assertEqual(comps['te2']['name'], 'CLIP-G (ViT-bigG/14)')
        self.assertEqual({p['name'] for p in comps['te1']['parts']}, {'encoder.layers'})
        self.assertEqual(comps['diffusion']['name'], 'UNet (SDXL)')
        # SD3 LoRA te3 (T5) fallback theo family + role
        keys3 = ['lora_te3_encoder_block_0_self_attn.lora_down.weight',
                 'lora_unet_joint_blocks_0_attn.lora_down.weight']
        r3 = model_probe.analyze_header(synth_header(keys3, meta={'ss_base_model_version': 'sd3'}))
        comps3 = {c['id']: c for c in r3['components']}
        self.assertEqual(comps3['te3']['name'], 'T5-XXL')
        # MOSS LoRA nhận diện qua layers.N.proj.q
        moss_keys = ['diffusion_model.layers.0.proj.q.lora_A.weight',
                     'diffusion_model.layers.1.proj.q.lora_A.weight']
        rm = model_probe.analyze_header(synth_header(moss_keys))
        self.assertEqual(rm['arch']['kind'], 'lora')
        self.assertEqual(rm['arch']['family'], 'moss')
        cm = rm['components'][0]
        self.assertEqual(cm['name'], 'DiT (MOSS-Image)')
        pm = {p['name']: p for p in cm['parts']}
        self.assertEqual(pm['layers']['count'], 2)

    def test_quant_comfy(self):
        keys = ['model.diffusion_model.double_blocks.0.img_attn.qkv.weight',
                'model.diffusion_model.double_blocks.0.img_attn.qkv.comfy_quant']
        r = model_probe.analyze_header(synth_header(keys, dtype='F8_E4M3'))
        self.assertEqual(r['quant']['scheme'], 'comfy_quant')
        self.assertIn('comfy_marker', r['flags'])
        self.assertEqual(r['tensors'], 2)

    def test_bad_files(self):
        td = tempfile.mkdtemp(prefix='mlab_probe_')
        bad = {
            'gguf.safetensors': b'GGUF' + b'\0' * 64,
            'zip.safetensors': b'PK\x03\x04' + b'\0' * 64,
            'trunc.safetensors': struct.pack('<Q', 1000) + b'{}',
            'list.safetensors': struct.pack('<Q', 5) + b'[1,2]',
            'junk.safetensors': struct.pack('<Q', 4) + b'junk',
        }
        for name, data in bad.items():
            p = os.path.join(td, name)
            with open(p, 'wb') as f:
                f.write(data)
            r = model_probe.probe_safetensors_file(p)
            self.assertFalse(r['ok'], name)
            self.assertTrue(r['error'], name)


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp(prefix='mlab_srv_')
        cls.model_path = os.path.join(cls.td, 'tiny.safetensors')
        hdr = synth_header(['double_blocks.0.img_attn.qkv.weight', 'vector_in.weight'], meta={'ss_base_model_version': 'flux1'})
        cls.raw = make_safetensors(hdr, b'\0' * 32)
        with open(cls.model_path, 'wb') as f:
            f.write(cls.raw)
        cls.server = app.LabServer(('127.0.0.1', 0), app.Handler)
        cls.port = cls.server.server_address[1]
        cls.base = f'http://127.0.0.1:{cls.port}'
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def getj(self, path, headers=None):
        req = urllib.request.Request(self.base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode('utf-8'))

    def postj(self, path, obj, headers=None):
        data = json.dumps(obj).encode('utf-8')
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={'Content-Type': 'application/json', **(headers or {})}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode('utf-8'))

    def q(self, s):
        return urllib.parse.quote(s, safe='')

    def test_health_config_index(self):
        st, j = self.getj('/api/health')
        self.assertEqual((st, j['ok'], j['service']), (200, True, 'model-lab'))
        st, j = self.getj('/api/config')
        self.assertEqual(st, 200)
        self.assertTrue(j['default_dir'])
        with urllib.request.urlopen(self.base + '/', timeout=10) as r:
            self.assertIn(b'Model Lab', r.read())
            self.assertEqual(r.headers.get('X-Content-Type-Options'), 'nosniff')

    def test_browse_local(self):
        st, j = self.getj('/api/browse?dir=' + self.q(self.td))
        self.assertEqual(st, 200)
        self.assertEqual([f['name'] for f in j['files']], ['tiny.safetensors'])
        self.assertEqual(j['parent'], os.path.dirname(self.td))
        st, j = self.getj('/api/browse?dir=' + self.q(os.path.join(self.td, 'missing')))
        self.assertEqual(st, 400)
        root = os.path.abspath(os.sep)
        st, j = self.getj('/api/browse?dir=' + self.q(root))
        self.assertEqual(st, 200)
        self.assertIsNone(j['parent'])

    def test_local_analyze_and_hash(self):
        st, j = self.getj('/api/analyze?path=' + self.q(self.model_path))
        self.assertEqual(st, 200)
        self.assertTrue(j['ok'])
        self.assertEqual(j['arch']['family'], 'f1')
        self.assertEqual(j['backbone'], 'dit')
        self.assertEqual(j['size'], len(self.raw))
        self.assertNotIn('sha256', j)
        want = hashlib.sha256(self.raw).hexdigest()
        st, h1 = self.getj('/api/hash?path=' + self.q(self.model_path))
        self.assertEqual((st, h1['sha256'], h1['cached']), (200, want, False))
        st, h2 = self.getj('/api/hash?path=' + self.q(self.model_path))
        self.assertEqual((st, h2['sha256'], h2['cached']), (200, want, True))
        st, j = self.getj('/api/analyze?path=' + self.q(self.model_path) + '&hash=1')
        self.assertEqual(j.get('sha256'), want)
        st, j = self.getj('/api/analyze?path=' + self.q(os.path.join(self.td, 'nope.safetensors')))
        self.assertEqual(st, 400)
        txt = os.path.join(self.td, 'x.txt')
        with open(txt, 'w') as f:
            f.write('x')
        st, j = self.getj('/api/analyze?path=' + self.q(txt))
        self.assertEqual(st, 400)
        self.assertIn('đuôi file', j['error'])

    def test_remote_peek_against_fake_cdn(self):
        with FakeRemoteServer(self.raw) as url:
            st, j = self.postj('/api/analyze-remote', {'url': url})
            self.assertEqual(st, 200, j)
            self.assertTrue(j['ok'])
            self.assertEqual(j['arch']['family'], 'f1')
            self.assertEqual(j['size'], len(self.raw))
            self.assertNotIn('cached', j)
            st, j2 = self.postj('/api/analyze-remote', {'url': url})
            self.assertTrue(j2.get('cached'))
        # server không hỗ trợ Range (trả 200) vẫn đọc được
        with FakeRemoteServer(self.raw, range_ok=False) as url:
            st, j = self.postj('/api/analyze-remote', {'url': url + '?norange=1'})
            self.assertEqual(st, 200, j)
            self.assertEqual(j['arch']['family'], 'f1')
            self.assertEqual(j['size'], len(self.raw))
        # HTML thay vì file → lỗi thân thiện
        with FakeRemoteServer(b'<!DOCTYPE html><html>login required</html>', content_type='text/html') as url:
            st, j = self.postj('/api/analyze-remote', {'url': url})
            self.assertEqual(st, 400)
            self.assertIn('HTML', j['error'])

    def test_resolve_normalize(self):
        st, j = self.getj('/api/resolve?url=' + self.q('https://civitai.com/api/download/models/123?type=Model&format=SafeTensor'))
        self.assertEqual(st, 200)
        self.assertEqual(j['url'], 'https://civitai.com/api/download/models/123?type=Model&format=SafeTensor')
        st, j = self.getj('/api/resolve?url=' + self.q('http://www.civitai.red/api/download/models/456'))
        self.assertEqual(j['url'], 'https://civitai.com/api/download/models/456')
        st, j = self.getj('/api/resolve?url=' + self.q('https://example.com/foo'))
        self.assertEqual(st, 400)

    def test_security_guards(self):
        st, _ = self.getj('/api/health', {'Host': 'evil.example.com'})
        self.assertEqual(st, 403)
        st, _ = self.getj('/api/health', {'Origin': 'https://evil.example.com'})
        self.assertEqual(st, 403)
        st, _ = self.postj('/api/analyze-remote', {'url': 'file:///C:/Windows/win.ini'})
        self.assertEqual(st, 400)
        st, _ = self.postj('/api/analyze-remote', {'url': 'https://example.com/x.safetensors'}, {'Origin': 'https://evil.example.com'})
        self.assertEqual(st, 403)
        st, _ = self.postj('/api/analyze-remote', {'url': 'ftp://example.com/x.safetensors'})
        self.assertEqual(st, 400)
        st, _ = self.getj('/no-such-route')
        self.assertEqual(st, 404)


if __name__ == '__main__':
    unittest.main(verbosity=2)
