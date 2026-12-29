#pragma once
#include "config.h"
#include "kernel_operator.h"

// A2 BF16. Both paths own the AIC scratch space between TPipe resets.
namespace cce {
using namespace AscendC;
using BF = bfloat16_t;

// TPipe seeds M_MTE1 events 0..2 on A2. Using a seeded event for an
// independent L0 bank would let MTE1 overwrite it before Mmad is done.
constexpr uint32_t L0_EVENT = 3;
constexpr uint32_t L0_BANK = 32 * 1024 / sizeof(BF);
__aicore__ inline void startBanks() {
  SetFlag<HardEvent::MTE1_MTE2>(0);
  SetFlag<HardEvent::MTE1_MTE2>(1);
  SetFlag<HardEvent::M_MTE1>(L0_EVENT);
  SetFlag<HardEvent::M_MTE1>(L0_EVENT + 1);
}

__aicore__ inline void drainBanks() {
  for (uint32_t i = 0; i < 2; ++i) {
    WaitFlag<HardEvent::MTE1_MTE2>(i);
    WaitFlag<HardEvent::M_MTE1>(L0_EVENT + i);
  }
  PipeBarrier<PIPE_ALL>();
}

// extConfig packs the (row, column) offsets and extents in four 16-bit fields.
__aicore__ inline uint64_t loadRect(uint32_t row, uint32_t col, uint32_t height, uint32_t width) {
  return (uint64_t(row) << 48) | (uint64_t(col) << 32) | (uint64_t(height) << 16) | width;
}

// X @ W.T. L1 holds two streaming X tiles, two W tiles, and one X tile
// retained across consecutive vocabulary panels of the same token tile.
struct ProjectionCube {
  static constexpr uint32_t TM = 256, TN = 128, PK = 256, BK = 64;
  static constexpr uint32_t A = TM * PK, B = TN * PK;
  static_assert((3 * A + 2 * B) * sizeof(BF) == 512 * 1024);
  static_assert(TM * BK <= L0_BANK && TN * BK <= L0_BANK);
  static_assert(TM * TN * sizeof(float) <= 128 * 1024);
  LocalTensor<BF> a1, b1, a2, b2;
  LocalTensor<float> c;
  TBuf<TPosition::A1> l1;
  TBuf<TPosition::A2> l0a;
  TBuf<TPosition::B2> l0b;
  TBuf<TPosition::CO1> l0c;

  __aicore__ inline void begin(TPipe &pipe) {
    pipe.InitBuffer(l1, 512 * 1024);
    pipe.InitBuffer(l0a, 64 * 1024);
    pipe.InitBuffer(l0b, 64 * 1024);
    pipe.InitBuffer(l0c, 128 * 1024);
    a1 = l1.Get<BF>();
    b1 = a1[2 * A];
    a2 = l0a.Get<BF>();
    b2 = l0b.Get<BF>();
    c = l0c.Get<float>();
    const uint8_t pad[4] = {};
    SetFmatrix(1, TM, pad, FmatrixMode::FMATRIX_LEFT);
    startBanks();
  }

  template <uint32_t ROWS>
  __aicore__ inline void copy(LocalTensor<BF> dst, GlobalTensor<BF> src, uint32_t stride, uint32_t rows = ROWS) {
    Nd2NzParams p{1, static_cast<uint16_t>(rows), PK, 0, static_cast<uint16_t>(stride), ROWS, 1, 0};
    DataCopy(dst, src, p);
  }

  __aicore__ inline void compute(GlobalTensor<BF> x, GlobalTensor<BF> w, uint32_t k, bool reuse, bool packed,
                                 uint32_t cols, uint32_t rows) {
    for (uint32_t off = 0; off < k; off += PK) {
      const uint32_t slot = off / PK % 2;
      // Slot 0's release also protects the retained panel on row changes.
      auto left = a1[off == 0 ? 2 * (A + B) : slot * A];
      auto right = b1[slot * B];
      WaitFlag<HardEvent::MTE1_MTE2>(slot);
      // Issue the streaming W request ahead of the larger X load.
      // Both operands share the same bank-ready event.
      copy<TN>(right, w[off], k, cols);
      if (off != 0 || !reuse) {
        if (packed)
          DataCopy(left, x[off * TM], A);
        else
          copy<TM>(left, x[off], k, rows);
      }
      SetFlag<HardEvent::MTE2_MTE1>(slot);
      WaitFlag<HardEvent::MTE2_MTE1>(slot);
#pragma unroll
      for (uint32_t q = 0; q < PK; q += BK) {
        const uint32_t i = (q / BK) % 2;
        auto l = a2[i * L0_BANK];
        auto r = b2[i * L0_BANK];
        WaitFlag<HardEvent::M_MTE1>(L0_EVENT + i);
        LoadData3DParamsV2Pro p;
        p.channelSize = PK;
        p.extConfig = loadRect(0, q, TM, BK);
        LoadData(l, left, p);
        LoadData2DParams b;
        b.repeatTimes = TN * BK / 256;
        b.srcStride = 1;
        LoadData(r, right[q * TN], b);
        if (q + BK == PK) SetFlag<HardEvent::MTE1_MTE2>(slot);
        SetFlag<HardEvent::MTE1_M>(i);
        WaitFlag<HardEvent::MTE1_M>(i);
        // The final K slice hands L0C to Fixpipe via unit flag 3.
        MmadParams mad(TM, TN, BK, off + q + BK == k ? 3 : 2, false, off + q == 0);
        Mmad(c, l, r, mad);
        SetFlag<HardEvent::M_MTE1>(L0_EVENT + i);
      }
    }
  }

  __aicore__ inline void store(GlobalTensor<BF> dst) {
    FixpipeParamsV220 out(TN, TM, TM, TN, false);
    out.quantPre = QuantMode_t::F322BF16;
    out.unitFlag = 3;
    Fixpipe(dst, c, out);
  }
};
}  // namespace cce
