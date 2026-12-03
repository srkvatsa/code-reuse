"""Random Llama initialization and a fully offline byte tokenizer."""
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, PreTrainedTokenizerFast


def tokenizer(name):
    if name != "byte":
        return AutoTokenizer.from_pretrained(name)
    alphabet = ["<pad>", "<eos>", "<unk>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({s: i for i, s in enumerate(alphabet)}, [], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>",
                                  pad_token="<pad>", unk_token="<unk>")


def initialize(spec, tok, length, checkpoint=None):
    if checkpoint:
        model = AutoModelForCausalLM.from_pretrained(checkpoint)
        if model.get_input_embeddings().num_embeddings != len(tok):
            raise ValueError("Checkpoint and tokenizer vocabularies differ")
        if length > model.config.max_position_embeddings:
            raise ValueError("Requested context exceeds the checkpoint's context")
        eos = model.config.eos_token_id
        if tok.eos_token_id not in (eos if isinstance(eos, list) else [eos]):
            raise ValueError("Checkpoint and tokenizer EOS identities differ")
    else:
        config = LlamaConfig(**spec, vocab_size=len(tok), max_position_embeddings=length,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        model = AutoModelForCausalLM.from_config(config)
    model.config.use_cache = False
    return model
