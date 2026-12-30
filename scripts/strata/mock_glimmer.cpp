// Protocol-only test double. Never use for benchmarks or inference.
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <algorithm>

int main(int argc, char ** argv) {
    auto arg = [&](std::string key) {
        for (int i = 1; i + 1 < argc; i++) {
            if (argv[i] == key) return std::string(argv[i+1]);
        }
        return std::string();
    };
    if (arg("--gpus") != "1" || arg("--kv") != "fp16" || arg("--kv-swa") != "fp16" ||
        arg("--parallel") != "1" || arg("--suffix") != "0" || arg("--model").empty() ||
        arg("--prefill-chunk") != "1024" || std::getenv("IDLETOKEN_TEST_SENTINEL")) return 2;

    const std::string path(argv[0]);
    if (path.find("bad-ready") != std::string::npos) {
        std::cout << "READY 4096 stop" << std::endl;
        return 0;
    }
    std::cout << "INFO engine=mock arch=muse-glimmer backend=cuda gpus=1 vocab=202048 "
                 "batch_slots=1 kv_global=fp16 kv_swa=fp16 mtp=0 images=0 prefix_cache=1\n";
    std::cout << "READY " << arg("--ctx") << " stop" << std::endl;
    for (std::string line; std::getline(std::cin, line); ) {
        if (line == "STOP") continue;
        if (line == "QUIT") return 0;
        bool reuse = line.find(" cache_prompt=1 ") != std::string::npos;
        if (line.find("GEN ") != 0 || (!reuse && line.find(" cache_prompt=0 ") == std::string::npos)) return 3;
        if (reuse && path.find("reusable") == std::string::npos) return 5;
        if (path.find("dies") != std::string::npos) return 4;
        if (path.find("bad-token") != std::string::npos) {
            std::cout << "T 202048" << std::endl;
            continue;
        }
        auto n = std::count(line.begin(), line.end(), ',') + 1;
        if (path.find("bad-resume") != std::string::npos) std::cout << "RESUME 1\n";
        int cached = reuse ? static_cast<int>(n) - 1 : 0;
        if (cached) std::cout << "RESUME " << cached << '\n';
        if (path.find("bad-cache") != std::string::npos) n++;
        std::istringstream request(line.substr(4));
        int cap = 0;
        request >> cap;
        bool ignore = line.find("ignore_eos=1") != std::string::npos;
        int count = ignore ? cap : std::min(3, cap);
        std::cout << "PP " << n << ' ' << n << " 2.0 10.0\n";
        for (int i = 0; i < count; ++i) {
            if (path.find("invalid-bytes") != std::string::npos) {
                const int generated[] = {6110, 113, 5001};
                std::cout << "T " << generated[i % 3] << '\n';
                continue;
            }
            std::cout << "T " << ((!ignore && i == 2) ? 200008 : 32+i%2) << '\n';
        }
        std::cout << "DONE " << count << ' ' << n << " 2.0 5.0 "
                  << ((!ignore && count == 3) ? "stop" : "length") << " 0 0 " << cached << std::endl;
    }
}
