/*
 * range_coder.h — Header-only 16-symbol FIFO Range Coder (Subbotin/LZMA style).
 *
 * Carry-propagating 64-bit low + 32-bit range byte-renorm range coder.
 * Parameters: RC_PREC = 12, RC_TFREQ = 4096, RC_TOP = (1u << 24).
 *
 * Guarantees exact lossless FIFO invertibility for any sequence of 16-symbol
 * cumulative frequency tables cum[0..16] with cum[0] == 0, cum[16] == 4096,
 * and cum[i + 1] - cum[i] >= 1 for all i in 0..15.
 */
#ifndef LPGZ_RANGE_CODER_H
#define LPGZ_RANGE_CODER_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>

#define RC_PREC  12
#define RC_TFREQ (1u << RC_PREC)
#define RC_TOP   (1u << 24)

/* ------------------------------ Encoder ------------------------------ */

typedef struct {
    uint64_t low;
    uint32_t range;
    uint8_t  cache;
    uint64_t cache_size;
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} RangeEnc;

static inline void rc_enc_init(RangeEnc *enc, size_t initial_cap) {
    enc->low        = 0;
    enc->range      = 0xFFFFFFFFu;
    enc->cache      = 0;
    enc->cache_size = 1;
    enc->len        = 0;
    enc->cap        = initial_cap ? initial_cap : 4096;
    enc->buf        = (uint8_t *)malloc(enc->cap);
    if (!enc->buf) {
        fprintf(stderr, "range_coder: out of memory\n");
        exit(2);
    }
}

static inline void rc_enc_put_byte(RangeEnc *enc, uint8_t b) {
    if (__builtin_expect(enc->len == enc->cap, 0)) {
        enc->cap *= 2;
        enc->buf = (uint8_t *)realloc(enc->buf, enc->cap);
        if (!enc->buf) {
            fprintf(stderr, "range_coder: out of memory\n");
            exit(2);
        }
    }
    enc->buf[enc->len++] = b;
}

static inline void rc_enc_shift_low(RangeEnc *enc) {
    uint32_t low_hi = (uint32_t)(enc->low >> 24);
    if (low_hi != 0xFFu) {
        uint8_t carry = (uint8_t)(enc->low >> 32);
        rc_enc_put_byte(enc, (uint8_t)(enc->cache + carry));
        uint8_t fill = (uint8_t)(0xFFu + carry);
        while (--enc->cache_size > 0) {
            rc_enc_put_byte(enc, fill);
        }
        enc->cache = (uint8_t)(low_hi & 0xFFu);
        enc->cache_size = 1;
    } else {
        enc->cache_size++;
    }
    enc->low = (uint64_t)((uint32_t)enc->low << 8);
}

static inline void rc_enc_encode(RangeEnc *enc, uint32_t cum_lo, uint32_t freq) {
    uint32_t r = enc->range >> RC_PREC;
    enc->low  += (uint64_t)r * cum_lo;
    enc->range = r * freq;
    while (enc->range < RC_TOP) {
        rc_enc_shift_low(enc);
        enc->range <<= 8;
    }
}

static inline void rc_enc_encode_sym(RangeEnc *enc, const uint32_t cum[17], int sym) {
    rc_enc_encode(enc, cum[sym], cum[sym + 1] - cum[sym]);
}

static inline void rc_enc_finish(RangeEnc *enc) {
    for (int i = 0; i < 5; i++) {
        rc_enc_shift_low(enc);
    }
}

static inline void rc_enc_free(RangeEnc *enc) {
    free(enc->buf);
    enc->buf = NULL;
    enc->len = 0;
    enc->cap = 0;
}

/* ------------------------------ Decoder ------------------------------ */

typedef struct {
    const uint8_t *ptr;
    const uint8_t *end;
    uint32_t range;
    uint32_t code;
} RangeDec;

static inline uint8_t rc_dec_get_byte(RangeDec *dec) {
    return (dec->ptr < dec->end) ? *dec->ptr++ : 0;
}

static inline void rc_dec_init(RangeDec *dec, const uint8_t *data, size_t len) {
    dec->ptr   = data;
    dec->end   = data + len;
    dec->range = 0xFFFFFFFFu;
    dec->code  = 0;
    for (int i = 0; i < 5; i++) {
        dec->code = (dec->code << 8) | rc_dec_get_byte(dec);
    }
}

static inline int rc_dec_decode_sym(RangeDec *dec, const uint32_t cum[17]) {
    uint32_t r   = dec->range >> RC_PREC;
    uint32_t val = dec->code / r;
    if (__builtin_expect(val >= RC_TFREQ, 0)) val = RC_TFREQ - 1;

    /* 4-step branchless binary search over 16 symbols */
    int sym = 0;
    if (val >= cum[sym + 8]) sym += 8;
    if (val >= cum[sym + 4]) sym += 4;
    if (val >= cum[sym + 2]) sym += 2;
    if (val >= cum[sym + 1]) sym += 1;

    dec->code -= r * cum[sym];
    dec->range = r * (cum[sym + 1] - cum[sym]);
    while (dec->range < RC_TOP) {
        dec->code = (dec->code << 8) | rc_dec_get_byte(dec);
        dec->range <<= 8;
    }
    return sym;
}

#endif /* LPGZ_RANGE_CODER_H */
