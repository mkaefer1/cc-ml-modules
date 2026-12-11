#include <iostream>

#include "ml_general_net.h"
#include "parameters.h"


void ml_general_net(
    input_t global_in[8],
    result_t layer85_out[1]
) {

    // hls-fpga-machine-learning insert IO
    #pragma HLS ARRAY_RESHAPE variable=global_in complete dim=0
    #pragma HLS ARRAY_PARTITION variable=layer85_out complete dim=0
    #pragma HLS INTERFACE ap_vld port=global_in,layer85_out 
    #pragma HLS DATAFLOW

    // hls-fpga-machine-learning insert load weights
#ifndef __SYNTHESIS__
    static bool loaded_weights = false;
    if (!loaded_weights) {
        nnet::load_weights_from_txt<weight82_t, 1024>(w82, "w82.txt");
        nnet::load_weights_from_txt<bias82_t, 128>(b82, "b82.txt");
        nnet::load_weights_from_txt<weight83_t, 8192>(w83, "w83.txt");
        nnet::load_weights_from_txt<bias83_t, 64>(b83, "b83.txt");
        nnet::load_weights_from_txt<weight84_t, 2048>(w84, "w84.txt");
        nnet::load_weights_from_txt<bias84_t, 32>(b84, "b84.txt");
        nnet::load_weights_from_txt<weight85_t, 32>(w85, "w85.txt");
        nnet::load_weights_from_txt<bias85_t, 1>(b85, "b85.txt");
        loaded_weights = true;    }
#endif
    // ****************************************
    // NETWORK INSTANTIATION
    // ****************************************

    // hls-fpga-machine-learning insert layers

    Dense_MatMul_0_result_t layer82_out[128];
    #pragma HLS ARRAY_PARTITION variable=layer82_out complete dim=0

    layer60_t layer60_out[128];
    #pragma HLS ARRAY_PARTITION variable=layer60_out complete dim=0

    Dense_MatMul_1_result_t layer83_out[64];
    #pragma HLS ARRAY_PARTITION variable=layer83_out complete dim=0

    layer64_t layer64_out[64];
    #pragma HLS ARRAY_PARTITION variable=layer64_out complete dim=0

    Dense_MatMul_2_result_t layer84_out[32];
    #pragma HLS ARRAY_PARTITION variable=layer84_out complete dim=0

    layer68_t layer68_out[32];
    #pragma HLS ARRAY_PARTITION variable=layer68_out complete dim=0

    nnet::dense<input_t, Dense_MatMul_0_result_t, config82>(global_in, layer82_out, w82, b82); // Dense_MatMul_0

    nnet::relu<Dense_MatMul_0_result_t, layer60_t, ReLU_config60>(layer82_out, layer60_out); // Relu_0

    nnet::dense<layer60_t, Dense_MatMul_1_result_t, config83>(layer60_out, layer83_out, w83, b83); // Dense_MatMul_1

    nnet::relu<Dense_MatMul_1_result_t, layer64_t, ReLU_config64>(layer83_out, layer64_out); // Relu_1

    nnet::dense<layer64_t, Dense_MatMul_2_result_t, config84>(layer64_out, layer84_out, w84, b84); // Dense_MatMul_2

    nnet::relu<Dense_MatMul_2_result_t, layer68_t, ReLU_config68>(layer84_out, layer68_out); // Relu_2

    nnet::dense<layer68_t, result_t, config85>(layer68_out, layer85_out, w85, b85); // Dense_MatMul_3

}

