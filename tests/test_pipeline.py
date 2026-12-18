import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import (Qwen2Config, Qwen2ForCausalLM, LlamaConfig, LlamaForCausalLM, Qwen3Config,
                          Qwen3ForCausalLM, Gemma2Config, Gemma2ForCausalLM)

from depthquant.pipeline import score, allocate, quantize
from depthquant.io import parameter_bits, read_tokens
from depthquant.prepare_data import select_kl
from depthquant.scoring import probe_inner_product


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(0)

    def exercise(self, family, average):
        config_type, model_type = {
            'qwen2': (Qwen2Config,Qwen2ForCausalLM),
            'qwen3': (Qwen3Config,Qwen3ForCausalLM),
            'llama': (LlamaConfig,LlamaForCausalLM),
            'gemma2': (Gemma2Config,Gemma2ForCausalLM),
        }[family]
        cfg = config_type(vocab_size=128,hidden_size=32,intermediate_size=64,
                         num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                         head_dim=8,attention_dropout=0.,tie_word_embeddings=False)
        cfg._attn_implementation='eager'
        model = model_type(cfg).eval()
        model.config.use_cache=False
        bundle = {role:[torch.randint(0,128,(1,12)) for _ in range(2)]
                  for role in ('calibration','kl_a','kl_b')}
        bundle['metadata']={'model_type':family}
        config=dict(average_bit=average,group_size=16,depth=2,probes=2,seed=0)
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            torch.save(bundle,output/'tokens.pt')
            read_tokens(output/'tokens.pt',128)
            original=copy.deepcopy(model.state_dict())
            items,paths,anchor=score(model,bundle['calibration'],config,output,'cpu')
            self.assertEqual(len(items),3*16)
            allocation=allocate(model,bundle,config,items,paths,anchor,output,'cpu')
            self.assertEqual(parameter_bits(items,anchor),parameter_bits(items,allocation))
            for name,value in model.state_dict().items():
                self.assertTrue(torch.equal(value,original[name]),name)
            resumed=allocate(model,bundle,config,items,paths,anchor,output,'cpu')
            self.assertEqual(allocation,resumed)
            quantize(model,bundle,config,allocation,output,'cpu')
            restored=model_type.from_pretrained(output/'checkpoint',attn_implementation='eager').eval()
            ids=bundle['kl_a'][0]
            with torch.no_grad():
                left=model(ids).logits
                right=restored(ids).logits
            self.assertTrue(torch.isfinite(left).all())
            self.assertTrue(torch.equal(left,right))
            diagnostics=json.loads((output/'range_diagnostics.json').read_text())
            self.assertEqual(len(diagnostics),21)
            state = torch.load(output/'quantization_state.pt', weights_only=True)
            for layer, modules in allocation.items():
                for name, bits in modules.items():
                    key = f'model.layers.{layer}.{name}'
                    self.assertEqual(bits, state[key][3])
                    scope = [1,2] if average == 2 else [2,3,4]
                    self.assertEqual(scope, diagnostics[key]['protected_bit_widths'])
                    counts = diagnostics[key]['explicit_search_bit_group_counts']
                    self.assertEqual(sum(counts.values()), sum(b in scope for b in bits))
            report = output/'layer_000.json'
            cache = json.loads(report.read_text())
            cache[0]['parameter_bits'] += 1
            report.write_text(json.dumps(cache))
            with self.assertRaisesRegex(ValueError, 'candidate cache'):
                allocate(model,bundle,config,items,paths,anchor,output,'cpu')

    def test_qwen2_three_stages(self):
        self.exercise('qwen2',3)

    def test_qwen3_lowbit_three_stages(self):
        self.exercise('qwen3',2)

    def test_llama_midbit_three_stages(self):
        self.exercise('llama',2.5)

    def test_gemma_three_stages(self):
        self.exercise('gemma2',3)

    def test_overlap_filter(self):
        calibration=[torch.arange(100).view(1,-1)]
        pool=[torch.arange(start,start+80).view(1,-1) for start in (0,1000,2000,3000,4000)]
        a,b,record=select_kl(calibration,pool,samples=2,audit_length=64)
        self.assertEqual(record['accepted_pool_indices'],[1,2,3,4])
        self.assertEqual(len(a),len(b))

    def test_half_precision_projection_overflow(self):
        gradient=torch.full((1024,),128.,dtype=torch.float16)
        perturbation=torch.ones_like(gradient)
        self.assertTrue(torch.isinf((gradient*perturbation).sum()))
        self.assertEqual(float(probe_inner_product(gradient,perturbation)),131072.)
        gradient.fill_(1024.)
        perturbation.fill_(128.)
        self.assertTrue(torch.isinf(gradient*perturbation).all())
        self.assertEqual(float(probe_inner_product(gradient,perturbation)),134217728.)



if __name__=='__main__':
    unittest.main()
