


/********************************************************************
 TWO-LAYER CNN IMPLEMENTATION USING 3 DMAs
 SM16 SIGN-MAGNITUDE FORMAT (Q10.5)

 LAYER 1:
   conv3x3 → 5 filters    (DMA0)
   conv4x4 → 2 filters    (DMA1)
   conv5x5 → 1 filter     (DMA2)

   TX packet format (layer1):
       [kernel SM16 values]  +  [7x7 image pixels in SM16]

   RX packet format (layer1):
       [7x7 output feature map in SM16]
       - Valid regions:
           3x3 → 5x5 valid  (first 25 entries)
           4x4 → 4x4 valid  (first 16 entries)
           5x5 → 3x3 valid  (first  9 entries)

   We pad valid outputs into 7x7 and store as 8 channels:
       Layer1_Output[8][49]

 LAYER 2:
   Input: 7x7x8 from Layer1_Output
   conv3x3 → 1 filter (DMA0)
   conv4x4 → 1 filter (DMA1)
   conv5x5 → 1 filter (DMA2)

   For each kernel size:
       For each input channel (0..7):
          TX = [kernel] + [that channel's 7x7 map]
          RX = 7x7 map (valid in first 25/16/9)
          Accumulate valid region in float
       Convert accumulated float map back to SM16
       Center into 7x7 and print.
********************************************************************/

#include "xaxidma.h"
#include "xparameters.h"
#include "xil_printf.h"
#include "xil_cache.h"
#include <stdint.h>
#include <string.h>
#include <math.h>

/***************************************************************
   SM16 ENCODE / DECODE HELPERS
****************************************************************/
uint16_t to_sm16(int intval, int frac, int force_sign)
{
    uint16_t sign = ((intval < 0) | force_sign) ? 1 : 0;
    int absval = (intval < 0) ? -intval : intval;

    uint16_t magnitude = ((absval << 5) | (frac & 0x1F)) & 0x7FFF;

    return (sign << 15) | magnitude;
}

float sm16_to_float(uint16_t x)
{
    int sign = (x >> 15) & 1;
    int intval = (x >> 5) & 0x3FF;  // 10 bits integer
    int frac  = x & 0x1F;           // 5-bit fractional

    float v = intval + frac / 32.0f;
    return sign ? -v : v;
}

uint16_t float_to_sm16(float v)
{
    int sign = (v < 0.0f) ? 1 : 0;
    float av = sign ? -v : v;

    int intval = (int)av;
    float fracf = av - (float)intval;

    int frac = (int)(fracf * 32.0f + 0.5f);   // round to nearest 1/32

    if (frac >= 32) {
        frac = 0;
        intval += 1;
    }

    if (intval > 0x3FF)
        intval = 0x3FF;

    uint16_t magnitude = ((intval << 5) | (frac & 0x1F)) & 0x7FFF;
    return (sign << 15) | magnitude;
}

void print_sm16(uint16_t x)
{
    int sign = (x >> 15) & 1;
    int intval = (x >> 5) & 0x3FF;
    int frac = x & 0x1F;   // 5 bits fractional

    int frac1000 = (frac * 1000) / 32;   // scale to 3 decimal places

    if(sign)
        xil_printf("-%d.%03d ", intval, frac1000);
    else
        xil_printf(" %d.%03d ", intval, frac1000);
}

/***************************************************************
   CONSTANTS
****************************************************************/
#define H   7
#define W   7
#define IMG_SIZE (H*W)        // 49

#define K3_SIZE 9
#define K4_SIZE 16
#define K5_SIZE 25

#define F3 5     // 5 filters (3x3)
#define F4 2     // 2 filters (4x4)
#define F5 1     // 1 filter  (5x5)

#define OUT_SIZE (H*W)        // 7x7 = 49 samples from RTL

// VALID REGION SIZES
#define OUT3_VALID 25   // 5x5
#define OUT4_VALID 16   // 4x4
#define OUT5_VALID 9    // 3x3

// NUMBER OF CHANNELS AFTER LAYER 1
#define L1_CHANNELS (F3 + F4 + F5)   // 5 + 2 + 1 = 8

XAxiDma DMA0, DMA1, DMA2;

/***************************************************************
   LAYER 1 INPUT IMAGE & KERNELS
****************************************************************/

// 7×7 image
int img_int[IMG_SIZE];
int img_frac[IMG_SIZE];

// 5 kernels of 3×3
int k3_int[F3][K3_SIZE];
int k3_frac[F3][K3_SIZE];

// 2 kernels of 4×4
int k4_int[F4][K4_SIZE];
int k4_frac[F4][K4_SIZE];

// 1 kernel of 5×5
int k5_int[F5][K5_SIZE];
int k5_frac[F5][K5_SIZE];

/***************************************************************
   DMA BUFFERS (16-bit format)
****************************************************************/
uint16_t TxBuf[200];
uint16_t RxBuf[200];

uint16_t Out3[F3][OUT_SIZE];   // layer1 raw outputs
uint16_t Out4[F4][OUT_SIZE];
uint16_t Out5[F5][OUT_SIZE];

// LAYER 1 FINAL PADDED OUTPUTS: 8 channels × 7x7
uint16_t Layer1_Output[L1_CHANNELS][OUT_SIZE];  // 8 x 49

/***************************************************************
   LAYER 2 KERNELS (for simplicity: same kernel for all channels)
****************************************************************/
uint16_t L2_K3[K3_SIZE];   // 3x3
uint16_t L2_K4[K4_SIZE];   // 4x4
uint16_t L2_K5[K5_SIZE];   // 5x5

/***************************************************************/
u32 dma_idle(u32 base, int off)
{
    return (XAxiDma_ReadReg(base, off) & 0x2);
}

/***************************************************************/
int RunDMA(XAxiDma *dma, u32 baseaddr, uint16_t *Tx, int TxCount, uint16_t *Rx, int RxCount)
{
    int TxBytes = TxCount * 2;
    int RxBytes = RxCount * 2;

    Xil_DCacheFlushRange((UINTPTR)Tx, TxBytes);
    Xil_DCacheInvalidateRange((UINTPTR)Rx, RxBytes);

    if (XAxiDma_SimpleTransfer(dma, (UINTPTR)Rx, RxBytes, XAXIDMA_DEVICE_TO_DMA))
        return -1;

    if (XAxiDma_SimpleTransfer(dma, (UINTPTR)Tx, TxBytes, XAXIDMA_DMA_TO_DEVICE))
        return -1;

    while(!dma_idle(baseaddr, 0x04));
    while(!dma_idle(baseaddr, 0x34));

    Xil_DCacheInvalidateRange((UINTPTR)Rx, RxBytes);
    return 0;
}

/***************************************************************
   INITIALIZE LAYER 1 IMAGE + FILTERS
****************************************************************/


/***************************************************************
   PLACE VALID FEATURE MAP INTO CENTER OF 7×7
****************************************************************/
void PlaceInto7x7(uint16_t *dst7, uint16_t *src, int out_h, int out_w)
{
    // Clear all to zero first
    for (int i = 0; i < OUT_SIZE; i++)
        dst7[i] = 0;

    int row_pad = (7 - out_h) / 2;
    int col_pad = (7 - out_w) / 2;

    for (int r = 0; r < out_h; r++)
    {
        for (int c = 0; c < out_w; c++)
        {
            dst7[(r + row_pad)*7 + (c + col_pad)] = src[r*out_w + c];
        }
    }
}

/***************************************************************
   PRINT FULL 7×7 FEATURE MAP
****************************************************************/
void Print7x7(const char *name, uint16_t *buf)
{
    xil_printf("\n=== %s (7x7) ===\n", name);

    for(int r=0; r<7; r++)
    {
        for(int c=0; c<7; c++)
        {
            print_sm16(buf[r*7 + c]);
        }
        xil_printf("\n");
    }
}

/***************************************************************
                             MAIN
****************************************************************/
int main()
{
    xil_printf("\n========== CNN LAYER1 + LAYER2 (SM16 + 3 DMAs) ==========\n");

    InitializeDataLayer1();
    InitializeDataLayer2();

    XAxiDma_Config *cfg;

    // DMA0 (3×3 filters)
    cfg = XAxiDma_LookupConfig(XPAR_AXI_DMA_0_DEVICE_ID);
    XAxiDma_CfgInitialize(&DMA0, cfg);

    // DMA1 (4×4 filters)
    cfg = XAxiDma_LookupConfig(XPAR_AXI_DMA_1_DEVICE_ID);
    XAxiDma_CfgInitialize(&DMA1, cfg);

    // DMA2 (5×5 filter)
    cfg = XAxiDma_LookupConfig(XPAR_AXI_DMA_2_DEVICE_ID);
    XAxiDma_CfgInitialize(&DMA2, cfg);

    xil_printf("DMAs initialized.\n");

    /***********************************************************
     *            LAYER 1 : 3×3, 4×4, 5×5
     ***********************************************************/
    // ---- 3x3, 5 filters, DMA0 ----
    for(int f=0; f<F3; f++)
    {
        int idx = 0;

        // Kernel
        for(int i=0;i<K3_SIZE;i++)
            TxBuf[idx++] = to_sm16(k3_int[f][i], k3_frac[f][i], 0);

        // Image (7x7)
        for(int i=0;i<IMG_SIZE;i++)
            TxBuf[idx++] = to_sm16(img_int[i], img_frac[i], 0);

        RunDMA(&DMA0, XPAR_AXI_DMA_0_BASEADDR,
               TxBuf, idx, RxBuf, OUT_SIZE);

        memcpy(Out3[f], RxBuf, OUT_SIZE * 2);
    }

    // ---- 4x4, 2 filters, DMA1 ----
    for(int f=0; f<F4; f++)
    {
        int idx = 0;

        // Kernel
        for(int i=0;i<K4_SIZE;i++)
            TxBuf[idx++] = to_sm16(k4_int[f][i], k4_frac[f][i], 0);

        // Image
        for(int i=0;i<IMG_SIZE;i++)
            TxBuf[idx++] = to_sm16(img_int[i], img_frac[i], 0);

        RunDMA(&DMA1, XPAR_AXI_DMA_1_BASEADDR,
               TxBuf, idx, RxBuf, OUT_SIZE);

        memcpy(Out4[f], RxBuf, OUT_SIZE * 2);
    }

    // ---- 5x5, 1 filter, DMA2 ----
    {
        int idx = 0;

        // Kernel
        for(int i=0;i<K5_SIZE;i++)
            TxBuf[idx++] = to_sm16(k5_int[0][i], k5_frac[0][i], 0);

        // Image
        for(int i=0;i<IMG_SIZE;i++)
            TxBuf[idx++] = to_sm16(img_int[i], img_frac[i], 0);

        RunDMA(&DMA2, XPAR_AXI_DMA_2_BASEADDR,
               TxBuf, idx, RxBuf, OUT_SIZE);

        memcpy(Out5[0], RxBuf, OUT_SIZE * 2);
    }

    /***********************************************************
     * BUILD LAYER 1 PADDED OUTPUTS (7×7×8)
     ***********************************************************/
    uint16_t temp7[OUT_SIZE];
    int ch = 0;

    // 3x3 → 5x5 valid → pad into 7x7
    for(int f=0; f<F3; f++)
    {
        uint16_t valid5x5[OUT3_VALID];
        // first 25 entries are valid:
        memcpy(valid5x5, Out3[f], OUT3_VALID * 2);

        PlaceInto7x7(temp7, valid5x5, 5, 5);
        memcpy(Layer1_Output[ch], temp7, OUT_SIZE * 2);

        char name[50];
        sprintf(name, "L1 3x3 Filter %d", f);
        Print7x7(name, temp7);

        ch++;
    }

    // 4x4 → 4x4 valid
    for(int f=0; f<F4; f++)
    {
        uint16_t valid4x4[OUT4_VALID];
        memcpy(valid4x4, Out4[f], OUT4_VALID * 2);

        PlaceInto7x7(temp7, valid4x4, 4, 4);
        memcpy(Layer1_Output[ch], temp7, OUT_SIZE * 2);

        char name[50];
        sprintf(name, "L1 4x4 Filter %d", f);
        Print7x7(name, temp7);

        ch++;
    }

    // 5x5 → 3x3 valid
    {
        uint16_t valid3x3[OUT5_VALID];
        memcpy(valid3x3, Out5[0], OUT5_VALID * 2);

        PlaceInto7x7(temp7, valid3x3, 3, 3);
        memcpy(Layer1_Output[ch], temp7, OUT_SIZE * 2);

        Print7x7("L1 5x5 Filter", temp7);
        ch++;
    }

    xil_printf("\n[INFO] Layer1_Output has %d channels stored.\n", ch);

    /***********************************************************
     *                  LAYER 2 (3×3, 4×4, 5×5)
     *   Multi-channel conv via repeated 2D conv + sum
     ***********************************************************/

    // ---------- L2 : 3x3 (DMA0) ----------
    {
        float acc3[OUT3_VALID];
        for(int i=0;i<OUT3_VALID;i++) acc3[i] = 0.0f;

        // For each channel, run conv and accumulate valid 5x5
        for(int c=0;c<L1_CHANNELS;c++)
        {
            int idx = 0;

            // same L2_K3 for all channels (can be extended later)
            for(int i=0;i<K3_SIZE;i++)
                TxBuf[idx++] = L2_K3[i];

            // image = this channel's 7x7 map
            for(int i=0;i<OUT_SIZE;i++)
                TxBuf[idx++] = Layer1_Output[c][i];

            RunDMA(&DMA0, XPAR_AXI_DMA_0_BASEADDR,
                   TxBuf, idx, RxBuf, OUT_SIZE);

            // RxBuf[0..24] = valid 5x5
            for(int i=0;i<OUT3_VALID;i++)
                acc3[i] += sm16_to_float(RxBuf[i]);
        }

        // Convert accumulated float to SM16
        uint16_t L2_3_valid[OUT3_VALID];
        for(int i=0;i<OUT3_VALID;i++)
            L2_3_valid[i] = float_to_sm16(acc3[i]);

        uint16_t L2_3_7x7[OUT_SIZE];
        PlaceInto7x7(L2_3_7x7, L2_3_valid, 5, 5);
        Print7x7("L2 3x3 (sum over 8 ch)", L2_3_7x7);
    }

    // ---------- L2 : 4x4 (DMA1) ----------
    {
        float acc4[OUT4_VALID];
        for(int i=0;i<OUT4_VALID;i++) acc4[i] = 0.0f;

        for(int c=0;c<L1_CHANNELS;c++)
        {
            int idx = 0;

            for(int i=0;i<K4_SIZE;i++)
                TxBuf[idx++] = L2_K4[i];

            for(int i=0;i<OUT_SIZE;i++)
                TxBuf[idx++] = Layer1_Output[c][i];

            RunDMA(&DMA1, XPAR_AXI_DMA_1_BASEADDR,
                   TxBuf, idx, RxBuf, OUT_SIZE);

            for(int i=0;i<OUT4_VALID;i++)
                acc4[i] += sm16_to_float(RxBuf[i]);
        }

        uint16_t L2_4_valid[OUT4_VALID];
        for(int i=0;i<OUT4_VALID;i++)
            L2_4_valid[i] = float_to_sm16(acc4[i]);

        uint16_t L2_4_7x7[OUT_SIZE];
        PlaceInto7x7(L2_4_7x7, L2_4_valid, 4, 4);
        Print7x7("L2 4x4 (sum over 8 ch)", L2_4_7x7);
    }

    // ---------- L2 : 5x5 (DMA2) ----------
    {
        float acc5[OUT5_VALID];
        for(int i=0;i<OUT5_VALID;i++) acc5[i] = 0.0f;

        for(int c=0;c<L1_CHANNELS;c++)
        {
            int idx = 0;

            for(int i=0;i<K5_SIZE;i++)
                TxBuf[idx++] = L2_K5[i];

            for(int i=0;i<OUT_SIZE;i++)
                TxBuf[idx++] = Layer1_Output[c][i];

            RunDMA(&DMA2, XPAR_AXI_DMA_2_BASEADDR,
                   TxBuf, idx, RxBuf, OUT_SIZE);

            for(int i=0;i<OUT5_VALID;i++)
                acc5[i] += sm16_to_float(RxBuf[i]);
        }

        uint16_t L2_5_valid[OUT5_VALID];
        for(int i=0;i<OUT5_VALID;i++)
            L2_5_valid[i] = float_to_sm16(acc5[i]);

        uint16_t L2_5_7x7[OUT_SIZE];
        PlaceInto7x7(L2_5_7x7, L2_5_valid, 3, 3);
        Print7x7("L2 5x5 (sum over 8 ch)", L2_5_7x7);
    }

    xil_printf("\n========== DONE ==========\n");
    return 0;
}


