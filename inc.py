# The two tokenize() methods that feed LLM text encoders, cut out of conditioner.hpp as they are.
import re, sys
t = open(sys.argv[1] + "/src/conditioning/conditioner.hpp", encoding="utf-8").read()
def cut(struct, last):
    a = t.index("std::tuple<std::vector<int>, std::vector<float>, std::vector<float>> tokenize(", t.index(f"struct {struct} : public Conditioner"))
    b = t.index("\n    }\n", t.index(last, a)) + 7
    return "    " + t[a:b]
open(sys.argv[2] + "/llm.inc", "w", encoding="utf-8").write(cut("LLMEmbedder", "return {tokens, weights, mask};"))
open(sys.argv[2] + "/ltx.inc", "w", encoding="utf-8").write(cut("LTXAVEmbedder", "return {tokens, weights, mask};"))
