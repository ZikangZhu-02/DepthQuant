import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from transformers import Qwen2Config,Qwen2ForCausalLM,Qwen2Tokenizer

from depthquant.io import tokenizer_identity


class CliTests(unittest.TestCase):
    def test_checkpoint_and_resume_entrypoint(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cfg=Qwen2Config(vocab_size=128,hidden_size=32,intermediate_size=64,
                num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                tie_word_embeddings=False)
            cfg._attn_implementation='eager'
            model=Qwen2ForCausalLM(cfg)
            model.save_pretrained(root/'model')
            vocabulary={'[UNK]':0,'<eos>':1,**{f'w{i}':i+2 for i in range(126)}}
            (root/'vocab.json').write_text(json.dumps(vocabulary),encoding='utf-8')
            (root/'merges.txt').write_text('#version: 0.2\n',encoding='utf-8')
            tokenizer=Qwen2Tokenizer(vocab_file=str(root/'vocab.json'),merges_file=str(root/'merges.txt'),
                                     unk_token='[UNK]',eos_token='<eos>',pad_token='<eos>')
            tokenizer.save_pretrained(root/'model')
            bundle={role:[torch.randint(3,128,(1,12)) for _ in range(2)]
                    for role in ('calibration','kl_a','kl_b')}
            bundle['metadata']=dict(model_type='qwen2',tokenizer_identity=tokenizer_identity(tokenizer))
            torch.save(bundle,root/'tokens.pt')
            env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
            argv=[sys.executable,'-B','-m','depthquant.run','--model',str(root/'model'),
                '--tokens',str(root/'tokens.pt'),'--output',str(root/'run'),'--device','cpu',
                '--dtype','bfloat16','--group-size','16','--probes','2']
            for _ in range(2):
                result=subprocess.run(argv,env=env,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            self.assertIn('Already complete',result.stdout)
            self.assertTrue(json.loads((root/'run/completion.json').read_text())['complete'])
            tokenizer.from_pretrained(root/'run/checkpoint')
            bundle['metadata']['tokenizer_identity']='incorrect'
            torch.save(bundle,root/'wrong.pt')
            argv[argv.index('--tokens')+1]=str(root/'wrong.pt')
            result=subprocess.run(argv,env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('does not match the selected tokenizer',result.stderr)


if __name__=='__main__':
    unittest.main()
