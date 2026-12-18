#include "acsoe/llama_http.hpp"
#include <curl/curl.h>
#include <json-c/json.h>
#include <limits>
#include <memory>
#include <stdexcept>

namespace acsoe {
namespace {
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
Json own(json_object* p) { if (!p) throw std::runtime_error("JSON allocation failed"); return Json(p,&json_object_put); }
json_object* require(json_object* obj, const char* key, json_type type) {
    json_object* val{};
    if (!json_object_object_get_ex(obj,key,&val) || !json_object_is_type(val,type)) throw std::runtime_error(std::string("invalid JSON field: ")+key);
    return val;
}
void add(json_object* obj,const char* key,json_object* val) {
    auto p = own(val);
    if (json_object_object_add(obj,key,p.get()) != 0) throw std::runtime_error("JSON insert failed");
    p.release();
}
struct CurlInit { CurlInit(){if(curl_global_init(CURL_GLOBAL_DEFAULT)!=CURLE_OK) throw std::runtime_error("curl init failed");} ~CurlInit(){curl_global_cleanup();} };
constexpr std::size_t response_limit = 64*1024*1024;
std::size_t sink(char* data,std::size_t size,std::size_t nmemb,void* ptr) noexcept {
    auto& out = *static_cast<std::string*>(ptr);
    if (size && nmemb > (response_limit-out.size())/size) return 0;
    try { out.append(data,size*nmemb); return size*nmemb; } catch (...) { return 0; }
}
Json post(const std::string& url,json_object* request,long timeout) {
    static CurlInit init;
    using Curl = std::unique_ptr<CURL,decltype(&curl_easy_cleanup)>;
    Curl curl(curl_easy_init(),&curl_easy_cleanup);
    if (!curl) throw std::runtime_error("curl handle failed");
    using Headers = std::unique_ptr<curl_slist,decltype(&curl_slist_free_all)>;
    Headers headers(curl_slist_append(nullptr,"Content-Type: application/json"),&curl_slist_free_all);
    if (!headers) throw std::runtime_error("HTTP header allocation failed");
    std::string body = json_object_to_json_string_ext(request,JSON_C_TO_STRING_PLAIN), response;
    const auto set = [&](CURLoption option, auto val) { if(curl_easy_setopt(curl.get(),option,val)!=CURLE_OK) throw std::runtime_error("curl option failed"); };
    set(CURLOPT_URL,url.c_str()); set(CURLOPT_HTTPHEADER,headers.get());
    set(CURLOPT_POST,1L); set(CURLOPT_POSTFIELDS,body.data()); set(CURLOPT_POSTFIELDSIZE_LARGE,static_cast<curl_off_t>(body.size()));
    set(CURLOPT_PROXY,""); set(CURLOPT_FOLLOWLOCATION,0L); set(CURLOPT_NOSIGNAL,1L);
    set(CURLOPT_CONNECTTIMEOUT,5L); set(CURLOPT_TIMEOUT,timeout);
    set(CURLOPT_WRITEFUNCTION,&sink); set(CURLOPT_WRITEDATA,&response);
    const auto rc = curl_easy_perform(curl.get());
    if (rc != CURLE_OK) throw std::runtime_error(std::string("local model request failed: ")+curl_easy_strerror(rc));
    long status{}; curl_easy_getinfo(curl.get(),CURLINFO_RESPONSE_CODE,&status);
    if (status != 200) throw std::runtime_error("local model HTTP status "+std::to_string(status));
    using Tok = std::unique_ptr<json_tokener,decltype(&json_tokener_free)>;
    Tok parser(json_tokener_new(),&json_tokener_free);
    if (!parser) throw std::runtime_error("JSON parser allocation failed");
    auto* raw = json_tokener_parse_ex(parser.get(),response.data(),static_cast<int>(response.size()));
    Json result(raw,&json_object_put);
    if (json_tokener_get_error(parser.get()) != json_tokener_success || !result || !json_object_is_type(result.get(),json_type_object)) throw std::runtime_error("invalid JSON response");
    return result;
}
}
LlamaHttp::LlamaHttp(std::uint16_t port,long timeout_seconds):base_("http://127.0.0.1:"+std::to_string(port)),timeout_(timeout_seconds) {
    if (!port || timeout_seconds<=0) throw std::invalid_argument("invalid local endpoint");
}
std::vector<Token> LlamaHttp::tokenize(std::string_view prompt) {
    if (prompt.size()>static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::runtime_error("prompt too large");
    auto req=own(json_object_new_object());
    add(req.get(),"content",json_object_new_string_len(prompt.data(),static_cast<int>(prompt.size())));
    add(req.get(),"add_special",json_object_new_boolean(1)); add(req.get(),"parse_special",json_object_new_boolean(0));
    auto res=post(base_+"/tokenize",req.get(),timeout_);
    auto arr=require(res.get(),"tokens",json_type_array);
    std::vector<Token> out; out.reserve(json_object_array_length(arr));
    for (std::size_t i=0;i<json_object_array_length(arr);++i) {
        auto* v=json_object_array_get_idx(arr,i);
        if (!json_object_is_type(v,json_type_int)) throw std::runtime_error("invalid token type");
        const auto t=json_object_get_int64(v);
        if(t<0 || t>std::numeric_limits<Token>::max()) throw std::runtime_error("invalid token ID");
        out.push_back(static_cast<Token>(t));
    }
    return out;
}
Generation LlamaHttp::generate(std::span<const Token> prompt,std::size_t max_new_tokens) {
    if (prompt.empty() || !max_new_tokens || max_new_tokens>static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::invalid_argument("invalid generation size");
    auto req=own(json_object_new_object()); auto arr=own(json_object_new_array());
    for(auto t:prompt) { auto v=own(json_object_new_int(t)); if(json_object_array_add(arr.get(),v.get())!=0) throw std::runtime_error("token append failed"); v.release(); }
    add(req.get(),"prompt",json_object_get(arr.get())); add(req.get(),"n_predict",json_object_new_int(static_cast<int>(max_new_tokens)));
    add(req.get(),"temperature",json_object_new_double(0)); add(req.get(),"stream",json_object_new_boolean(0)); add(req.get(),"cache_prompt",json_object_new_boolean(0));
    auto res=post(base_+"/completion",req.get(),timeout_);
    json_object* val{};
    if(json_object_get_boolean(require(res.get(),"truncated",json_type_boolean))) throw std::runtime_error("backend truncated context; align server -c with context budget");
    const auto evaluated=json_object_get_int64(require(res.get(),"tokens_evaluated",json_type_int));
    if(evaluated<0 || static_cast<std::uint64_t>(evaluated)!=prompt.size()) throw std::runtime_error("backend evaluated a different number of prompt tokens");
    const auto* text=require(res.get(),"content",json_type_string);
    const auto n=json_object_get_int64(require(res.get(),"tokens_predicted",json_type_int));
    if(n<0 || static_cast<std::uint64_t>(n)>max_new_tokens) throw std::runtime_error("backend exceeded requested generation budget");
    bool hit=static_cast<std::uint64_t>(n)==max_new_tokens;
    if(json_object_object_get_ex(res.get(),"stop_type",&val) && json_object_is_type(val,json_type_string)) hit = hit || std::string_view(json_object_get_string(val))=="limit";
    return {std::string(json_object_get_string(const_cast<json_object*>(text)),static_cast<std::size_t>(json_object_get_string_len(text))),hit};
}
}
