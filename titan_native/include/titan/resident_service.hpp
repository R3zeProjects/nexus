#pragma once
#include "titan/control.hpp"

#include <streambuf>
#include <string_view>

namespace titan::service::v1 {
using Profile=titan::control::v1::Profile;

/// A single model, one independent plain-text command at a time. Returns a CLI status.
/// No retry on wire::Closed. A model-source failure terminates this session.
int serve(std::streambuf& source,std::streambuf& target,std::string_view path,Profile);
} // namespace titan::service::v1
