#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>
using F = std::vector<std::pair<std::string, float>>;
F parse_prompt_attention(const std::string& text);
int main() {
    const std::vector<std::pair<std::string, F>> changed = {
        {"a (red: 0.5) fox", {{"a ", 1.f}, {"red", 0.5f}, {" fox", 1.f}}}, {"(red:0.5 )", {{"red", 0.5f}}}, {"(red:\t+1.25\n)", {{"red", 1.25f}}}, {"(red: -.5)", {{"red", -0.5f}}}, {"(red: 0)", {{"red", 0.f}}},
        {"((red: 0.5) fox: 2)", {{"red", 1.f}, {" fox", 2.f}}}, {"score 2:1)", {{"score 2:1)", 1.f}}}, {"[red:0.5)", {{"red:0.5)", 1 / 1.1f}}}, {"(score: 2)", {{"score", 2.f}}}, {"(red:" + std::string(4096, ' ') + "0.5)", {{"red", 0.5f}}}};
    const std::vector<std::pair<std::string, F>> same = {
        {"a red fox, at 10:30", {{"a red fox, at 10:30", 1.f}}}, {"(red:1.5)", {{"red", 1.5f}}}, {"(red)", {{"red", 1.1f}}}, {"[red]", {{"red", 1 / 1.1f}}}, {"(red: 1 2)", {{"red: 1 2", 1.1f}}}, {"(red: )", {{"red: ", 1.1f}}}, {"(red: blue)", {{"red: blue", 1.1f}}},
        {"(red:1.2.3)", {{"red:1.2.3", 1.1f}}}, {R"(\(score: 2\))", {{"(score: 2)", 1.f}}}, {R"(\(red:1.5\))", {{"(red:1.5)", 1.f}}}, {"ratio 16:9", {{"ratio 16:9", 1.f}}}, {"(unbalanced", {{"unbalanced", 1.1f}}}, {"(a: ", {{"a: ", 1.1f}}}, {"", {{"", 1.f}}},
        {"DAYBREAK", {{"DAYBREAK", 1.f}}}, {"((red:1.5) fox:2)", {{"red", 3.f}, {" fox", 2.f}}}};
    for (int k = 0; k < 2; ++k) {
        int bad = 0; const auto& L = k ? same : changed;
        for (const auto& r : L) {
            F o = parse_prompt_attention(r.first); bool ok = o.size() == r.second.size();
            for (size_t i = 0; ok && i < o.size(); ++i) ok = o[i].first == r.second[i].first && std::fabs(o[i].second - r.second[i].second) < 1e-5f;
            if (!ok) { ++bad; std::printf("  differs: %.40s ->", r.first.c_str()); for (auto& x : o) std::printf(" [%.40s | %g]", x.first.c_str(), x.second); std::printf("\n"); }
        }
        std::printf("Z PW %s: %d of %d as wanted\n", k ? "unchanged cases" : "changed cases", (int)L.size() - bad, (int)L.size());
    }
}
