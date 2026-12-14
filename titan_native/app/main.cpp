#include "titan/control.hpp"
#include "titan/catalog_service.hpp"
#include "titan/weights.hpp"
#include "titan/weights_service.hpp"
#include "titan/decoder_service.hpp"
#include "titan/completion_service.hpp"
#include "titan/resident_service.hpp"

#include <csignal>
#include <iostream>
#include <string_view>

namespace {
namespace api = titan::control::v1;
using View = std::string_view;

int invalid(std::streambuf& channel) {
    api::wire::publish(channel, R"({"event":"fatal","reason":"invalid_arguments"})");
    return 2;
}

int dispatch(int argc, char** argv) {
    auto& out = *std::cout.rdbuf();
    if (argc < 2) return invalid(out);
    const View operation{argv[1]};
    if (argc == 2 && operation == "--version") {
        api::wire::publish(out, "nexus-titan S5a-dev");
        return 0;
    }
    if (argc == 2 && operation == "--capabilities") {
        api::capabilities(out);
        return 0;
    }
    if (operation == "--serve-v1") {
        auto profile=api::Profile::direct;
        if (argc==5 && View{argv[3]}=="--profile") {
            const View mode{argv[4]};
            if (mode=="staged") profile=api::Profile::staged;
            else if (mode!="direct") return invalid(out);
        } else if (argc!=3) return invalid(out);
        return titan::service::v1::serve(*std::cin.rdbuf(),out,argv[2],profile);
    }
    if (operation == "--complete") {
        if (argc!=5 || View{argv[3]}!="--steps") return invalid(out);
        return titan::completion::v1::once(stdin,out,argv[2],argv[4]);
    }
    if (operation == "--decode-ids") {
        if (argc!=7 || View{argv[3]}!="--ids" || View{argv[5]}!="--steps") return invalid(out);
        return titan::decoder::v1::once(out,argv[2],argv[4],argv[6]);
    }
    if (operation == "--scan-weights") {
        namespace weights = titan::weights::v1;
        if (argc == 3) return weights::once(out,argv[2],weights::default_bytes);
        if (argc != 5 || View{argv[3]} != "--window-bytes") return invalid(out);
        const auto window = weights::window_arg(argv[4]);
        if (!window) return invalid(out);
        return weights::once(out,argv[2],*window);
    }
    if (operation == "--inspect-gguf" || operation == "--catalog-v1") {
        if (argc != 3) return invalid(out);
        if (operation == "--inspect-gguf") return titan::catalog::v1::once(out, argv[2]);
        titan::catalog::v1::serve(*std::cin.rdbuf(), out, argv[2]);
        return 0;
    }
    if (operation == "--model" || operation == "--generate" || operation == "--gguf") {
        api::wire::publish(out, R"({"event":"fatal","reason":"not_implemented"})");
        return 3;
    }
    if (operation != "--control-v1") return invalid(out);
    auto profile = api::Profile::direct;
    if (argc == 4 && View{argv[2]} == "--profile") {
        const View mode{argv[3]};
        if (mode == "staged") profile = api::Profile::staged;
        else if (mode != "direct") return invalid(out);
    } else if (argc != 2) {
        return invalid(out);
    }
    api::serve(*std::cin.rdbuf(), out, profile);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (std::signal(SIGPIPE, SIG_IGN) == SIG_ERR) return 5;
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        return dispatch(argc, argv);
    } catch (api::wire::Closed) {
        return 4;
    } catch (...) {
        // Never retry a partially published frame or expose an exception's text.
        return 5;
    }
}
