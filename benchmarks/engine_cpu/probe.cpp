// Diagnostic binary only. Not part of nexus-titan or its installation.
#include "observation.hpp"

#include <bit>
#include <charconv>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace bench {
namespace {
using Token=cpu::Token;
using View=std::string_view;

Token decimal(View text) {
    Token value{};
    const auto* end=text.data()+text.size();
    const auto [pos,ec]=std::from_chars(text.data(),end,value);
    if (ec!=std::errc{} || pos!=end) throw std::invalid_argument("invalid number");
    return value;
}

struct Snapshot final {
    Token cpu_id{},threads{};
    Count peak{};
    std::optional<Count> physical{};

    Snapshot() {
        std::ifstream status("/proc/self/status");
        std::string line,label,value,units;
        bool pinned=false;
        while (std::getline(status,line)) {
            std::istringstream fields(line);
            fields>>label;
            if (label=="Threads:") fields>>threads;
            if (label=="VmHWM:") {
                if (!(fields>>peak>>units) || units!="kB") throw std::runtime_error("invalid VmHWM");
                peak*=1024;
            }
            if (label=="Cpus_allowed_list:" && fields>>value) {
                cpu_id=decimal(value); // Reject ranges and multiple CPUs.
                pinned=true;
            }
        }
        if (!pinned || threads!=1 || !peak) throw std::runtime_error("unverified CPU/threads/RSS");
        std::ifstream counters("/proc/self/io");
        Count n{};
        while (counters>>label>>n) if (label=="read_bytes:") physical=n;
    }
};

auto ns(Clock::duration elapsed) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}

void measure(const cpu::wt::Store& store,Observation& source,cpu::Prompt ids,
             Token steps,std::optional<Clock::duration> opening) {
    const auto start_bytes=source.bytes,start_calls=source.calls;
    source.tokens=0;
    cpu::Options options{};
    options.sink=&source;
    const Snapshot before;
    const auto start=Clock::now();
    const auto reply=cpu::run(store,ids,steps,options);
    const auto end=Clock::now();
    const Snapshot after;
    if (!reply) throw std::runtime_error(std::string(cpu::reason(reply.error())));
    const auto stats=store.stats();
    if (source.tokens!=steps || reply->ids.size()!=steps || reply->reused_tokens ||
        reply->forwarded_tokens!=ids.size()+steps-1 || reply->stopped ||
        stats.live || stats.slots || before.cpu_id!=after.cpu_id || !store.verify())
        throw std::runtime_error("inconsistent observation");

    std::cout << R"({"mode":")" << (opening ? "cold" : "warm")
              << R"(","cpu":)" << before.cpu_id
              << R"(,"threads_before":)" << before.threads
              << R"(,"threads_after":)" << after.threads
              << R"(,"open_ns":)" << (opening ? std::to_string(ns(*opening)) : "null")
              << R"(,"open_bytes":)" << (opening ? std::to_string(start_bytes) : "null")
              << R"(,"request_ns":)" << ns(end-start)
              << R"(,"prefill_ns":)" << ns(source.first-start)
              << R"(,"decode_ns":)" << (steps>1 ? std::to_string(ns(source.last-source.first)) : "null")
              << R"(,"prefill_bytes":)" << source.first_bytes-start_bytes
              << R"(,"decode_bytes":)" << source.bytes-source.first_bytes
              << R"(,"read_calls":)" << source.calls-start_calls
              << R"(,"vmhwm_bytes":)" << after.peak
              << R"(,"kv_bytes":)" << reply->kv_bytes
              << R"(,"workspace_bound_bytes":)" << reply->workspace_bound_bytes
              << R"(,"peak_payload_bytes":)" << stats.peak
              << R"(,"read_bytes":)";
    if (before.physical && after.physical && *after.physical>=*before.physical)
        std::cout << *after.physical-*before.physical;
    else std::cout << "null";
    std::cout << R"(,"ids":[)";
    for (std::size_t i=0;i<reply->ids.size();++i)
        std::cout << (i ? "," : "") << reply->ids[i];
    // Do not round or serialize floats as decimal. Hash in the parent, outside timing.
    std::cout << R"(],"logits":[)";
    for (std::size_t i=0;i<reply->logits.size();++i)
        std::cout << (i ? "," : "") << std::bit_cast<std::uint32_t>(reply->logits[i]);
    std::cout << "]}\n";
}
} // namespace
} // namespace bench

int main(int argc,char** argv) try {
    using namespace bench;
    if (argc<5 || argc>static_cast<int>(cpu::max_context)+4)
        throw std::invalid_argument("usage: probe MODEL WINDOW_BYTES STEPS ID [ID ...]");
    cpu::wt::Options options{};
    options.bytes=decimal(argv[2]);
    options.windows=1;
    const auto steps=decimal(argv[3]);
    std::vector<Token> ids;
    for (int i=4;i<argc;++i) ids.push_back(decimal(argv[i]));

    const auto open_start=Clock::now();
    auto file=nx::ModelSource::open(argv[1]);
    if (!file) throw std::runtime_error(std::string(nx::load_reason(file.error())));
    auto source=std::make_shared<Observation>(*file);
    auto store=cpu::wt::Store::attach(source,options);
    if (!store) throw std::runtime_error(std::string(cpu::wt::reason(store.error())));
    const auto opening=Clock::now()-open_start;
    measure(*store,*source,ids,steps,opening);
    measure(*store,*source,ids,steps,std::nullopt);
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "engine_cpu: " << e.what() << '\n';
    return 1;
}
