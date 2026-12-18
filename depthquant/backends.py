"""Full-depth pricing uses plain GPTQ; only final replay refines ranges."""
from .mixed_bit_gptq import AsymmetricMinMaxQuantizer, MixedBitGPTQ
from .refinement import RangeQuantizer


def build_gptq_backend(args, module, *, refine=False):
    if refine:
        quantizer = RangeQuantizer(args.groupsize, args.refined_bits)
    else:
        quantizer = AsymmetricMinMaxQuantizer(groupsize=args.groupsize)
    return MixedBitGPTQ(module, quantizer)
