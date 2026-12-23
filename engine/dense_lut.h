// Shared by C++ and GLSL. Offsets in 32-bit words of the scratch buffer.
// The first 288 words hold token IDs and two sets of RoPE frequencies.
#define STELLA_TABLES_BEGIN 288u
#define STELLA_SIGNS        (STELLA_TABLES_BEGIN)
#define STELLA_NL           (STELLA_SIGNS + 32u)
#define STELLA_FP4          (STELLA_NL + 4u)
#define STELLA_IQ3S         (STELLA_FP4 + 4u)
#define STELLA_IQ3XXS       (STELLA_IQ3S + 512u)
#define STELLA_IQ2S         (STELLA_IQ3XXS + 256u)
#define STELLA_IQ2XS        (STELLA_IQ2S + 2048u)
#define STELLA_IQ2XXS       (STELLA_IQ2XS + 1024u)
#define STELLA_IQ1S         (STELLA_IQ2XXS + 512u)
#define STELLA_TABLES_END   (STELLA_IQ1S + 4096u)
