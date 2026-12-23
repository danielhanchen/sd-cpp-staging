#include "tokenizers/gemma_tokenizer.h"
#include <cstdio>
#include <fstream>
#include <iterator>
int main(int c, char** v) { GemmaTokenizer t; std::ifstream in(v[1], std::ios::binary); std::string all{std::istreambuf_iterator<char>(in), {}}; size_t a = 0, b;
    while ((b = all.find('\0', a)) != std::string::npos) { std::vector<int> ids; if (!t.encode(all.substr(a, b - a), ids)) { puts("ERR"); return 1; } for (int x : ids) printf("%d ", x); puts(""); a = b + 1; } }
