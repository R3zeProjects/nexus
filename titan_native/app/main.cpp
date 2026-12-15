#include "titan/control.hpp"
#include "titan/qwen2_service.hpp"
#include "titan/qwen4_service.hpp"
#include "titan/dense_service.hpp"
#include "titan/qcpu_service.hpp"
#include "titan/catalog_service.hpp"
#include "titan/ple_service.hpp"
#include "titan/qwen4_hc_init_service.hpp"
#include "titan/qwen4_hc_prenorm_service.hpp"
#include "titan/qwen4_hc_combine_service.hpp"
#include "titan/weights.hpp"
#include "titan/weights_service.hpp"
#include "titan/decoder_service.hpp"
#include "titan/completion_service.hpp"
#include "titan/resident_service.hpp"
#include "titan/decoder.hpp"

#include <charconv>
#include <csignal>
#include <iostream>
#include <optional>
#include <string_view>

namespace {
namespace api = titan::control::v1;
using View = std::string_view;

int invalid(std::streambuf& channel) {
    api::wire::publish(channel, R"({"event":"fatal","reason":"invalid_arguments"})");
    return 2;
}

bool positive(View value,std::uint64_t cap,std::optional<std::uint64_t>& target) noexcept {
    if (value.empty() || target) return false;
    std::uint64_t n{};
    const auto end=value.data()+value.size();
    const auto [where,ec]=std::from_chars(value.data(),end,n);
    if (where!=end || ec!=std::errc{} || !n || n>cap) return false;
    target=n;
    return true;
}

int dispatch(int argc, char** argv) {
    auto& out = *std::cout.rdbuf();
    if (argc < 2) return invalid(out);
    const View operation{argv[1]};
    if (argc == 2 && operation == "--version") {
        api::wire::publish(out, "nexus-titan S24-dev");
        return 0;
    }
    if (argc == 2 && operation == "--capabilities") {
        api::capabilities(out);
        return 0;
    }
    const bool delta=operation=="--serve-v5";
    const bool turns=operation=="--serve-v7";
    const bool answers=operation=="--serve-v6" || turns;
    if (operation=="--serve-v2" || operation=="--serve-v3" || operation=="--serve-v4" || delta || answers) {
        namespace cpu=titan::decoder::v1;
        const bool snapshots=operation=="--serve-v4" || delta || answers;
        const bool prefix=snapshots || operation=="--serve-v3";
        if (argc<3 || argc%2==0 || argc>(answers ? 23 : snapshots ? 17 : (prefix ? 9 : 7))) return invalid(out);
        std::optional<api::Profile> profile;
        std::optional<View> marker;
        std::optional<std::uint64_t> bytes,budget,slots,stride;
        std::optional<bool> decode;
        std::optional<std::uint64_t> answer_bytes,ttl;
        std::optional<bool> compact;
        for (int i=3;i<argc;i+=2) {
            const View name{argv[i]},value{argv[i+1]};
            if (name=="--profile" && !profile) {
                if (value=="staged") profile=api::Profile::staged;
                else if (value=="direct") profile=api::Profile::direct;
                else return invalid(out);
            } else if (name=="--cancel-file" && !marker && !value.empty()) marker=value;
            else if (prefix && name=="--session-bytes") {
                if (!positive(value,cpu::max_budget,bytes)) return invalid(out);
            } else if (answers && name=="--answer-bytes") {
                if (!positive(value,cpu::max_budget,answer_bytes)) return invalid(out);
            } else if (answers && name=="--answer-ttl-ms") {
                if (!positive(value,86400000,ttl)) return invalid(out);
            } else if (answers && name=="--snapshot-codec" && !compact.has_value()) {
                if (value!="raw" && value!="delta") return invalid(out);
                compact=value=="delta";
            } else if (snapshots && name=="--snapshot-bytes") {
                if (!positive(value,cpu::max_budget,budget)) return invalid(out);
            } else if (snapshots && name=="--slots") {
                if (!positive(value,64,slots)) return invalid(out);
            } else if (snapshots && name=="--stride") {
                if (!positive(value,262144,stride)) return invalid(out);
            } else if (snapshots && name=="--checkpoint-decode" && !decode.has_value()) {
                if (value!="on" && value!="off") return invalid(out);
                decode=value=="on";
            } else return invalid(out);
        }
        const titan::service::v1::PrefixOptions settings{
            profile.value_or(api::Profile::direct),marker,bytes.value_or(cpu::Options{}.bytes)};
        if (snapshots) {
            constexpr cpu::Checkpoints defaults;
            const cpu::Checkpoints journal{budget.value_or(defaults.bytes),slots.value_or(defaults.slots),
                stride.value_or(defaults.stride),decode.value_or(defaults.decode)};
            if (turns) {
                if ((!bytes && (answer_bytes || compact)) || (!answer_bytes && ttl) ||
                    (!compact && (budget || slots || stride || decode))) return invalid(out);
                titan::service::v1::ChatOptions config{settings,bytes.has_value()};
                if (compact) {config.journal=journal;config.delta=*compact;}
                config.answer_bytes=answer_bytes;
                config.ttl_ms=ttl.value_or(0);
                return titan::service::v1::serve_chat(*std::cin.rdbuf(),out,argv[2],config);
            }
            if (answers) {
                if (!answer_bytes || (!compact && (budget || slots || stride || decode))) return invalid(out);
                titan::completion::v1::AnswerOptions config{*answer_bytes,ttl.value_or(0)};
                if (compact.has_value()) {config.journal=journal;config.delta=*compact;}
                return titan::service::v1::serve_answers(*std::cin.rdbuf(),out,argv[2],settings,config);
            }
            const auto serve=delta ? titan::service::v1::serve_delta : titan::service::v1::serve_checkpoints;
            return serve(*std::cin.rdbuf(),out,argv[2],settings,journal);
        }
        if (prefix) return titan::service::v1::serve_prefix(*std::cin.rdbuf(),out,argv[2],settings);
        return titan::service::v1::serve_live(*std::cin.rdbuf(),out,argv[2],
                                             profile.value_or(api::Profile::direct),marker);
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
    if (operation=="--qwen2-chat") return titan::qcpu::v1::once_chat(stdin,out,argc,argv);
    if (operation=="--qwen2-decode-text") return titan::qcpu::v1::once_text(stdin,out,argc,argv);
    if (operation=="--qwen2-decode-ids") return titan::qcpu::v1::once(out,argc,argv);
    if (operation=="--qwen2-layout") return titan::dense::v1::layout(out,argc,argv);
    if (operation=="--qwen4-encode" || operation=="--qwen4-render") {
        namespace q=titan::qwen4::v1;
        q::Mode mode;
        mode.render=operation=="--qwen4-render";
        if (mode.render && argc==4 && View{argv[3]}=="--show-special") {
            mode.show=true;
        } else if (!mode.render && argc==5 && View{argv[3]}=="--special") {
            const View special{argv[4]};
            if (special=="all") mode.special=q::Special::all;
            else if (special!="literal") return invalid(out);
        } else if (argc!=3) return invalid(out);
        return q::once(stdin,out,argv[2],mode);
    }
    if (operation=="--qwen2-encode" || operation=="--qwen2-render") {
        namespace q=titan::qwen2::v1;
        q::Mode mode;
        mode.render=operation=="--qwen2-render";
        if (mode.render && argc==4 && View{argv[3]}=="--show-special") {
            mode.show=true;
        } else if (!mode.render && argc==5 && View{argv[3]}=="--special") {
            const View policy{argv[4]};
            if (policy=="all") mode.special=q::Special::all;
            else if (policy=="literal") mode.special=q::Special::literal;
            else if (policy!="user") return invalid(out);
        } else if (argc!=3) return invalid(out);
        return q::once(stdin,out,argv[2],mode);
    }
    if (operation == "--complete") {
        if (argc!=5 || View{argv[3]}!="--steps") return invalid(out);
        return titan::completion::v1::once(stdin,out,argv[2],argv[4]);
    }
    if (operation == "--decode-ids") {
        if (argc!=7 || View{argv[3]}!="--ids" || View{argv[5]}!="--steps") return invalid(out);
        return titan::decoder::v1::once(out,argv[2],argv[4],argv[6]);
    }
    if (operation=="--qwen4-hc-init") return titan::qwen4::hc::v1::once(out,argc,argv);
    if (operation=="--qwen4-hc-attn-prenorm") return titan::qwen4::hc::v1::prenorm_once(stdin,out,argc,argv);
    if (operation=="--qwen4-hc-combine") return titan::qwen4::hc::v1::combine_once(stdin,out,argc,argv);
    if (operation=="--qwen4-ple-step") return titan::ple::v1::step_once(stdin,out,argc,argv);
    if (operation=="--qwen4-ple-conv") return titan::ple::v1::conv_once(stdin,out,argc,argv);
    if (operation=="--qwen4-ple-gate") return titan::ple::v1::gate_once(stdin,out,argc,argv);
    if (operation=="--qwen4-ple-project") return titan::ple::v1::project_once(out,argc,argv);
    if (operation=="--qwen4-ple-read") return titan::ple::v1::read_once(out,argc,argv);
    if (operation=="--qwen4-ple-index") return titan::ple::v1::once(out,argc,argv);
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
