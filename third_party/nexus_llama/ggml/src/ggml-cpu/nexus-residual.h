#pragma once
// Conditional micro-matrices: W_core(x) and W_rescue(x) are disjoint
// row views into the original GGUF, not newly quantized or trained weights.
// Ranks are not fixed: per token, gate amplitudes choose the submatrix.
// The following SwiGLU and dense down projection implicitly add both
// contributions in their original order, without allocating a dense mask.
//
// Action 0: omit. 1: retain. 2: restore via the original up neuron.
// Conservative raw gate intervals approximate low absolute SiLU. Always
// evaluate nonfinite gates normally; no guarantee on the downstream error.
static inline int nx_residual_action(float g, int mode) {
    if (!mode || !isfinite(g)) return 1;
    const bool weak=(g > -0.32f && g < 0.24f) || g < -3.50f;
    if (!weak) return 1;
    if (mode==1) return 0;
    const bool negligible=(g > -0.072f && g < 0.068f) || g < -5.50f;
    return negligible ? 0 : 2;
}

// Do not infer the role from tensor names or dimensions. Only accept two
// adjacent products feeding an unswapped split-SwiGLU with identical input,
// independent outputs, and no extra consumer of the up projection.
static const struct ggml_tensor * nx_residual_gate(const struct ggml_cgraph * g, int idx) {
    if (!g || idx<=0 || idx+1>=g->n_nodes) return NULL;
    const struct ggml_tensor * gate=g->nodes[idx-1], * up=g->nodes[idx], * act=g->nodes[idx+1];
    const bool routed=up->op==GGML_OP_MUL_MAT_ID;
    if (act->op!=GGML_OP_GLU || ggml_get_glu_op(act)!=GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(act,1) || act->src[0]!=gate || act->src[1]!=up ||
        gate->op!=up->op || (!routed && up->op!=GGML_OP_MUL_MAT) ||
        gate->src[1]!=up->src[1] || gate->src[2]!=up->src[2] ||
        gate->src[3] || up->src[3] || gate->src[4] || up->src[4] ||
        !gate->data || gate->type!=GGML_TYPE_F32 || gate->nb[0]!=sizeof(float) ||
        !(gate->flags&GGML_TENSOR_FLAG_COMPUTE) || !(act->flags&GGML_TENSOR_FLAG_COMPUTE) ||
        !ggml_are_same_shape(gate,up) || (!routed && (up->ne[2]!=1 || up->ne[3]!=1)) ||
        up->flags&GGML_TENSOR_FLAG_OUTPUT || up->view_src || gate->data==up->data) return NULL;
    if (g->use_counts && g->visited_hash_set.size) {
        if (!ggml_node_has_n_uses(g,idx,1)) return NULL;
    } else {
        for (int i=idx+2;i<g->n_nodes;++i)
            for (int j=0;j<GGML_MAX_SRC && g->nodes[i]->src[j];++j)
                if (g->nodes[i]->src[j]==up) return NULL;
    }
    return gate;
}
