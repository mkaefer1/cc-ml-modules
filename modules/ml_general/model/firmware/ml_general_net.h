#ifndef ML_GENERAL_NET_H_
#define ML_GENERAL_NET_H_

#include "ap_fixed.h"
#include "ap_int.h"
#include "hls_stream.h"

#include "defines.h"


// Prototype of top level function for C-synthesis
void ml_general_net(
    input_t global_in[8],
    result_t layer85_out[1]
);

// hls-fpga-machine-learning insert emulator-defines


#endif
