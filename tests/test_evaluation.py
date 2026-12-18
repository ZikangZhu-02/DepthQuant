import math
import unittest

import torch
from datasets import Dataset,DatasetDict
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Qwen2Config,Qwen2ForCausalLM,Gemma2Config,Gemma2ForCausalLM,PreTrainedTokenizerFast

from depthquant.evaluate_ppl import evaluate,block_loss,bos_block
from depthquant.evaluate_zs import six_task_mean,TASKS
from depthquant.evaluation import evaluator
from depthquant.evaluation.models.hf_model import HFLM
from depthquant.evaluation.tasks import TASK_REGISTRY


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(0)

    def test_ppl_matches_native_qwen(self):
        cfg=Qwen2Config(vocab_size=128,hidden_size=32,intermediate_size=64,
                       num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2)
        cfg._attn_implementation='eager'
        model=Qwen2ForCausalLM(cfg).eval()
        model.config.use_cache=False
        ids=torch.randint(0,128,(1,32))
        with torch.no_grad():
            expected=torch.stack([block_loss(model(value).logits,value) for value in ids.split(16,dim=1)]).mean()
        before={key:value.clone() for key,value in model.state_dict().items()}
        first=evaluate(model,ids,'cpu',length=16)
        second=evaluate(model,ids,'cpu',length=16)
        self.assertEqual(first,second)
        self.assertAlmostEqual(first['perplexity'],math.exp(float(expected)),places=5)
        self.assertEqual(first['targets_per_chunk'],15)
        self.assertTrue(all(torch.equal(value,before[key]) for key,value in model.state_dict().items()))

    def test_gemma_bos_and_softcap(self):
        cfg=Gemma2Config(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            bos_token_id=2,eos_token_id=1,pad_token_id=0,sliding_window=8)
        cfg._attn_implementation='eager'
        model=Gemma2ForCausalLM(cfg).eval()
        model.config.use_cache=False
        ids=torch.randint(3,128,(1,32))
        with torch.no_grad():
            losses=[block_loss(model(bos_block(value,2)).logits,bos_block(value,2),True)
                    for value in ids.split(16,dim=1)]
        expected=math.exp(sum(float(value) for value in losses)/2)
        result=evaluate(model,ids,'cpu',length=16)
        self.assertEqual(result['targets_per_chunk'],14)
        self.assertAlmostEqual(result['perplexity'],expected,places=5)

    def test_real_six_task_requests_and_aggregation(self):
        # Synthetic documents validate the actual prompts/request code, not paper accuracy.
        fixture={
            'arc_challenge':[dict(id='1',question='What is warm?',choices=dict(text=['Fire','Ice'],label=['A','B']),answerKey='A')]*2,
            'arc_easy':[dict(id='1',question='What is cold?',choices=dict(text=['Ice','Fire'],label=['A','B']),answerKey='A')]*2,
            'hellaswag':[dict(ctx_a='A person walks',ctx_b='then',activity_label='walking',endings=['runs','eats','sleeps','jumps'],label='0')]*2,
            'piqa':[dict(goal='Stay warm',sol1='Wear a coat',sol2='Use ice',label=0)]*2,
            'winogrande':[dict(sentence='The coat is warm so _ is useful.',option1='coat',option2='ice',answer='1')]*2,
            'boolq':[dict(passage='Ice is cold.',question='is ice cold',label=True)]*2,
        }
        tasks=[]
        for name in TASKS:
            task=object.__new__(TASK_REGISTRY[name])
            data=Dataset.from_list(fixture[name])
            task.dataset=DatasetDict(train=data,validation=data,test=data)
            task._training_docs=task._fewshot_docs=None
            task.EVAL_HARNESS_NAME=name
            tasks.append(task)
        backend=Tokenizer(WordLevel({'[UNK]':0,'<eos>':1},unk_token='[UNK]'))
        backend.pre_tokenizer=Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',eos_token='<eos>')
        cfg=Qwen2Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2)
        cfg._attn_implementation='eager'
        model=Qwen2ForCausalLM(cfg).eval()
        lm=HFLM(pretrained=model,tokenizer=tokenizer,batch_size=1,max_length=2048)
        result=evaluator.simple_evaluate(model=lm,tasks=tasks,num_fewshot=0,no_cache=True,limit=2,bootstrap_iters=0)
        self.assertEqual(set(result['results']),set(TASKS))
        self.assertTrue(0<=six_task_mean(result['results'])<=100)


if __name__=='__main__':
    unittest.main()
