#pragma once

// Production decode: request x token shards produce a coherent lookup snapshot.
// One owner per request consumes that snapshot and commits the persistent tables.
namespace ascend_kernel {
constexpr uint32_t prepareTileBytes = 32768;
// Sorted QLI rows may end in -1 padding. This key follows every valid token
// even at the tiled limit and is exactly representable by the float merge.
constexpr int32_t qliPaddingKey = 1 << 24;

template<bool FromQli>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void PackShard(
    GM_ADDR htd, __gm__ int32_t* dth, __gm__ int32_t* query, __ubuf__ int32_t* records,
    uint32_t begin, uint32_t length, uint32_t cols, uint32_t capacity, bool compact, bool empty) {
    for (uint32_t i = threadIdx.x; i < length; i += 256) {
        int32_t token = query[begin + i];
        if constexpr (FromQli) {
            token = static_cast<uint32_t>(token) < cols - 1 ? token + 1 : qliPaddingKey;
        } else {
            token = token < 0 ? 0 : (token >= static_cast<int32_t>(cols) ? static_cast<int32_t>(cols - 1) : token);
        }
        int32_t slot = ECHO_WS_I32_MAX;
        if (!empty && (!FromQli || token != qliPaddingKey)) {
            if (compact) {
                int32_t hint = reinterpret_cast<__gm__ int16_t*>(htd)[token];
                if (hint > 0 && static_cast<uint32_t>(hint) <= capacity && dth[hint] == token) slot = hint;
            } else {
                slot = reinterpret_cast<__gm__ int32_t*>(htd)[token];
            }
        }
        const uint32_t slotCode = slot == ECHO_WS_I32_MAX ? 0u : static_cast<uint32_t>(slot + 1);
        reinterpret_cast<__ubuf__ float*>(records)[2 * i] = -static_cast<float>(token);
        records[2 * i + 1] = (slotCode << 16) | (begin + i);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(ECHO_WS_VF_THREADS) inline void CommitDecodeRow(
    GM_ADDR htdBase, __gm__ int32_t* dth, __gm__ int32_t* lru, __gm__ int32_t* freeSlots,
    __gm__ int32_t* avail, __gm__ int32_t* fifo, __gm__ uint8_t* fresh, __gm__ int32_t* missCount,
    __ubuf__ int32_t* records, uint32_t n, uint32_t capacity, uint32_t topk, uint32_t cols, bool reset, bool compact, int32_t paddingKey) {
    auto* htd = reinterpret_cast<__gm__ int32_t*>(htdBase);
    const uint32_t t = threadIdx.x;
    const uint32_t threads = ECHO_WS_VF_THREADS;
    auto* hit = records + 2 * n;
    auto* oldOrder = hit + capacity + 8;
    auto* sums = oldOrder + capacity;
    const uint32_t classificationWords = 2 * capacity + 72;
    auto* victims = hit + (3 * n > classificationWords ? 3 * n : classificationWords);
    // Reuse the classification area after the block-wide barrier below.
    auto* outCurrent = hit;
    auto* outTokens = hit + n;
    auto* outSlots = hit + 2 * n;
    const uint32_t available = reset ? capacity : static_cast<uint32_t>(*avail);
    const uint32_t occupied = capacity - available;
    const uint32_t pitch = ECHO_LRU_ROW_PITCH(capacity);
    const bool empty = occupied == 0;

    if (!empty) {
        for (uint32_t i = t; i <= capacity; i += threads) hit[i] = 0;
        for (uint32_t i = t; i < occupied; i += threads) oldOrder[i] = lru[i];
    }
    asc_syncthreads();
    const uint32_t lane = t % 32, warp = t / 32, warps = threads / 32;
    const uint32_t begin = n * warp / warps + lane, end = n * (warp + 1) / warps;
    const uint32_t throughLane = 0xffffffffu >> (31u - lane);
    uint32_t local = 0;
    const auto* keys = reinterpret_cast<__ubuf__ float*>(records);
    for (uint32_t i = begin; i < end; i += 32) {
        int32_t tok = static_cast<int32_t>(-keys[2 * i]);
        int32_t slot = (records[2 * i + 1] >> 16) - 1;
        bool head = i == 0 || keys[2 * i] != keys[2 * i - 2];
        if (tok != paddingKey) {
            if (slot < 0) local += (1u << 16) + head;
            else if (head) hit[slot] = 1;
        }
    }
    // Two independent 16-bit sums: raw misses set the eviction window, unique
    // misses set the admission count. The largest row contains 8192 queries.
    uint32_t prefix = WsExclusiveScan(local, sums);
    if (t + 1 == threads) sums[32] = prefix + local;
    const uint32_t warpPrefix = asc_shfl(prefix, 0, 32u);
    asc_syncthreads();
    uint32_t unique = static_cast<uint32_t>(sums[32]) & 65535u;
    uint32_t raw = static_cast<uint32_t>(sums[32]) >> 16;
    const uint32_t stripe = ((occupied + threads - 1) / threads) * 32;
    const uint32_t lo = warp * stripe, hi = lo + stripe;
    uint32_t localHits = 0;
    for (uint32_t i = lo + lane; i < hi && i < occupied; i += 32)
        localHits += hit[oldOrder[i]];
    uint32_t hitsBefore = 0, totalHits = 0;
    if (!empty) {
        uint32_t prefixHits = WsExclusiveScan(localHits, sums);
        hitsBefore = asc_shfl(prefixHits, 0, 32u);
        if (t + 1 == threads) sums[33] = prefixHits + localHits;
        asc_syncthreads();
        totalHits = sums[33];
    }
    uint32_t candidates = occupied - totalHits;
    uint32_t evict = raw > available ? raw - available : 0;
    if (evict > candidates) evict = candidates;
    uint32_t survivors = candidates - evict;
    uint32_t admissions = unique < available + evict ? unique : available + evict;
    uint32_t anchor = available + evict - admissions;
    for (uint32_t base = lo; base < hi && base < occupied; base += 32) {
        uint32_t i = base + lane;
        int32_t slot = i < occupied ? oldOrder[i] : 0;
        bool kept = i < occupied && hit[slot];
        uint32_t mask = asc_ballot(kept);
        uint32_t preceding = __popc(mask & (throughLane >> 1));
        if (kept) {
            lru[survivors + hitsBefore + preceding] = slot;
        } else if (i < occupied) {
            uint32_t candRank = i - hitsBefore - preceding;
            if (candRank < evict) {
                victims[candRank] = slot;
                freeSlots[available + candRank] = slot;
                if (!compact) {
                    const int32_t oldToken = dth[slot];
                    if (oldToken > 0 && static_cast<uint32_t>(oldToken) < cols)
                        htd[oldToken] = ECHO_WS_I32_MAX;
                }
                if (available + candRank < anchor) dth[slot] = ECHO_WS_I32_MAX;
            } else {
                lru[candRank - evict] = slot;
            }
        }
        hitsBefore += __popc(mask);
    }
    // All victim token loads must precede slot reuse. The UB barrier publishes
    // the victim list, and the SIMT grid fence orders DTH accesses within this row.
    if (!empty) WsSyncGrid(dth);
    else asc_syncthreads();
    if (reset) {
        if (!compact && t == 0) htd[0] = 0;
        for (uint32_t i = t; i <= capacity; i += threads) {
            if (i == 0 || i > admissions) dth[i] = ECHO_WS_I32_MAX;
        }
        for (uint32_t i = t; i < capacity + topk; i += threads)
            freeSlots[i] = i < capacity ? capacity - i : 0;
    }
    // The last unique miss before this warp is rank-1. Ballots handle duplicate
    // tokens crossing lane and warp boundaries without another global lookup.
    int32_t nextRank = static_cast<int32_t>(warpPrefix & 65535u);
    for (uint32_t i = begin; i < end; i += 32) {
        int32_t tok = static_cast<int32_t>(-keys[2 * i]);
        uint32_t payload = records[2 * i + 1];
        uint32_t flat = payload & 65535u;
        int32_t slot = tok == paddingKey ? 0 : static_cast<int32_t>(payload >> 16) - 1;
        bool head = slot < 0 && (i == 0 || keys[2 * i] != keys[2 * i - 2]);
        uint32_t mask = asc_ballot(head);
        uint32_t rank = nextRank + __popc(mask & throughLane) - 1;
        nextRank += __popc(mask);
        if (slot < 0) {
            slot = ECHO_WS_I32_MAX;
            if (rank < admissions) {
                uint32_t idx = anchor + rank;
                slot = reset ? (int32_t)(capacity - idx)
                             : (idx < available ? freeSlots[idx] : victims[idx - available]);
                if (head) {
                    if (compact) reinterpret_cast<__gm__ int16_t*>(htdBase)[tok] = static_cast<int16_t>(slot);
                    else htd[tok] = slot;
                    dth[slot] = tok;
                    outTokens[rank] = tok;
                    outSlots[rank] = slot;
                    lru[survivors + totalHits + rank] = slot;
                }
            }
        }
        outCurrent[flat] = slot;
    }
    for (uint32_t i = admissions + t; i < n; i += threads) {
        outTokens[i] = -1;
        outSlots[i] = -1;
    }
    for (uint32_t i = survivors + totalHits + admissions + t; i < pitch; i += threads)
        lru[i] = 0;
    if (t == 0) {
        *avail = anchor;
        *fifo = reset ? 3 : *fifo + 2;
        *fresh = 0;
        *missCount = admissions;
    }
}
}  // namespace ascend_kernel

extern "C" __global__ __aicore__ void echo_lru_commit(
    GM_ADDR htd, GM_ADDR dth, GM_ADDR lru, GM_ADDR freeSlots, GM_ADDR avail, GM_ADDR fifo,
    GM_ADDR packed, GM_ADDR reset, GM_ADDR fresh, GM_ADDR current, GM_ADDR count,
    GM_ADDR tokens, GM_ADDR slots, uint32_t p, uint32_t k, uint32_t b, uint32_t cols, uint32_t words, bool compact, int32_t paddingKey) {
    using namespace ascend_kernel;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    const uint32_t row = AscendC::GetBlockIdx();
    const uint32_t n = p * k;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, words * 4u);
    auto records = buf.Get<int32_t>();
    auto* ub = reinterpret_cast<__ubuf__ int32_t*>(records.GetPhyAddr());
    const bool resetRow = reinterpret_cast<__gm__ uint8_t*>(reset)[row] != 0;
    auto* currentRow = reinterpret_cast<__gm__ int32_t*>(current) + row * n;
    AscendC::GlobalTensor<int32_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packed) + row * 2 * n);
    AscendC::DataCopy(records[p == 1 ? 0 : 2 * n], input, 2 * n);
    auto ready = pipe.FetchEventID(AscendC::HardEvent::MTE2_V);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ready);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ready);
    if (p > 1) {
        auto keys = buf.Get<float>();
        auto src = keys[2 * n];
        AscendC::MrgSortSrcList<float> runs{src, src[2 * k], src[p >= 3 ? 4 * k : 0], src[p == 4 ? 6 * k : 0]};
        const auto runLength = static_cast<uint16_t>(k);
        uint16_t lens[4] = {runLength, runLength, static_cast<uint16_t>(p >= 3 ? k : 0),
                            static_cast<uint16_t>(p == 4 ? k : 0)};
        uint32_t used[4] = {};
        AscendC::MrgSort<float, false>(keys, runs, lens, used, (1u << p) - 1u, 1);
        WsVectorToScalar(pipe);
    }
    WsScalarToVector(pipe);
    asc_vf_call<CommitDecodeRow>(dim3(ECHO_WS_VF_THREADS),
        htd + row * cols * (compact ? sizeof(int16_t) : sizeof(int32_t)),
        reinterpret_cast<__gm__ int32_t*>(dth) + row * (b + 1),
        reinterpret_cast<__gm__ int32_t*>(lru) + row * ECHO_LRU_ROW_PITCH(b),
        reinterpret_cast<__gm__ int32_t*>(freeSlots) + row * (b + k),
        reinterpret_cast<__gm__ int32_t*>(avail) + row, reinterpret_cast<__gm__ int32_t*>(fifo) + row,
        reinterpret_cast<__gm__ uint8_t*>(fresh) + row, reinterpret_cast<__gm__ int32_t*>(count) + row,
        ub, n, b, k, cols,
        resetRow, compact, paddingKey);
    auto event = pipe.FetchEventID(AscendC::HardEvent::V_MTE3);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event);
    AscendC::GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(currentRow);
    AscendC::DataCopy(output, records[2 * n], n);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tokens) + row * n);
    AscendC::DataCopy(output, records[3 * n], n);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots) + row * n);
    AscendC::DataCopy(output, records[4 * n], n);
}

extern "C" __global__ __aicore__ void echo_lru_prepare(
    GM_ADDR htd, GM_ADDR dth, GM_ADDR pos, GM_ADDR workspace, GM_ADDR avail, GM_ADDR reset,
    uint32_t flat, uint32_t capacity, uint32_t cols, uint32_t shards, bool compact, bool fromQli) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    using namespace ascend_kernel;
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t row = block / shards;
    const uint32_t shard = block % shards;
    GM_ADDR htdRow = htd + row * cols * (compact ? sizeof(int16_t) : sizeof(int32_t));
    const bool resetRow = reinterpret_cast<__gm__ uint8_t*>(reset)[row] != 0;
    const bool empty = resetRow || reinterpret_cast<__gm__ int32_t*>(avail)[row] == static_cast<int32_t>(capacity);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, prepareTileBytes);
    auto tileData = buf.Get<int32_t>();
    auto* ub = reinterpret_cast<__ubuf__ int32_t*>(tileData.GetPhyAddr());
    auto* query = reinterpret_cast<__gm__ int32_t*>(pos) + row * flat;
    auto* reverse = reinterpret_cast<__gm__ int32_t*>(dth) + row * (capacity + 1);
    AscendC::GlobalTensor<int32_t> packed;
    packed.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace) + row * flat * 2);
    const uint32_t first = (flat / 8 * shard / shards) * 8;
    const uint32_t last = (flat / 8 * (shard + 1) / shards) * 8;
    constexpr uint32_t recordsPerTile = prepareTileBytes / (2 * sizeof(int32_t));
    for (uint32_t i = first; i < last; i += recordsPerTile) {
        uint32_t length = last - i < recordsPerTile ? last - i : recordsPerTile;
        if (fromQli) {
            asc_vf_call<PackShard<true>>(dim3(256), htdRow, reverse, query, ub, i, length, cols, capacity, compact, empty);
        } else {
            asc_vf_call<PackShard<false>>(dim3(256), htdRow, reverse, query, ub, i, length, cols, capacity, compact, empty);
        }
        auto written = pipe.FetchEventID(AscendC::HardEvent::V_MTE3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(written);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(written);
        AscendC::DataCopy(packed[2 * i], tileData, 2 * length);
        if (i + length < last || (resetRow && !compact)) {
            auto reuse = pipe.FetchEventID(AscendC::HardEvent::MTE3_V);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(reuse);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(reuse);
        }
    }
    if (!resetRow || compact) return;
    // Split on physical cache-line boundaries, even for odd row strides.
    const uint32_t rowBase = row * cols;
    const uint32_t align = rowBase % 16u;
    const uint32_t lines = (align + cols + 15u) / 16u;
    const uint32_t firstLine = lines * shard / shards;
    const uint32_t nextLine = lines * (shard + 1u) / shards;
    const uint32_t begin = firstLine == 0 ? 0 : firstLine * 16u - align;
    const uint32_t end = nextLine == lines ? cols : (nextLine == 0 ? 0 : nextLine * 16u - align);
    if (begin >= end) return;
    auto values = buf.Get<int32_t>();
    constexpr uint32_t tile = prepareTileBytes / sizeof(int32_t);
    AscendC::Duplicate(values, int32_t{0x7fffffff}, tile);
    auto event = pipe.FetchEventID(AscendC::HardEvent::V_MTE3);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event);
    AscendC::GlobalTensor<int32_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(htdRow));

    for (uint32_t j = begin; j < end; j += tile) {
        const uint32_t count = end - j < tile ? end - j : tile;
        AscendC::DataCopyExtParams cp{1, count * 4u, 0, 0, 0};
        AscendC::DataCopyPad(out[j], values, cp);
    }
}
