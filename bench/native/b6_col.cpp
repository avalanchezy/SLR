// B6 (PROTOCOL 3.2): per-column wrapper around the C++ Chimp, Chimp128, Gorilla ("gorillas") and Patas codecs of the
// ALP publication tree (cwida/ALP @31ca0ed publication/source_code/include, copied to third_party/alp_publication).
// The codec headers are used unmodified; the call sequence per 1024-value vector is the one of the publication's
// bench_compression_ratio/{chimp,chimp128,gorillas,patas}.cpp (one state object per column, Reset() per vector),
// except that the last, partial vector of a column is coded too (the publication drops it).
// 32-bit (f32) and 64-bit (f64) words are both native in these codecs, so no widening is needed.
//
// Container "B6C1" (every byte needed to decode is stored; nothing redundant; the archive size is the file size):
//   'B''6''C''1' | u8 codec (1 chimp, 2 chimp128, 3 gorillas, 4 patas) | u8 width (4|8) | u64 count
//   per vector of v = min(1024, rest) values (v derived from count):
//     chimp   : flags[ceil((v-1)/4)] | leading-zero blocks[3*ceil(n_lz/8)] | bit stream[ceil(bits/8)]
//     chimp128: flags[ceil((v-1)/4)] | leading-zero blocks[3*ceil(n_lz/8)] | packed u16[n_trail] | bit stream
//     gorillas: flags[ceil((v-1)/4)] | bit stream
//     patas   : packed u16 metadata[v] | byte stream
//   (n_lz, n_trail and the stream lengths are derived from the flags / metadata while decoding.)
//
// Usage:
//   b6_col enc <chimp|chimp128|gorillas|patas> <4|8> in.raw out.b6   -> stdout JSON {values, bytes}
//   b6_col dec in.b6 out.raw
//   b6_col encm <codec>:<4|8>:in.raw:out.b6 ...   /  b6_col decm in.b6:out.raw ...   (several jobs per process)
//   b6_col time <codec> <warmup> <reps> <4|8>:col.raw [...]          (Tier A; pin with taskset outside)
#include "chimp/chimp.hpp"
#include "chimp/chimp128.hpp"
#include "gorillas/gorillas.hpp"
#include "patas/patas.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t VS  = 1024;
constexpr size_t PAD = 64;
enum Codec : uint8_t { CHIMP = 1, CHIMP128 = 2, GORILLAS = 3, PATAS = 4 };

Codec codec_of(const std::string& s) {
	if (s == "chimp") return CHIMP;
	if (s == "chimp128") return CHIMP128;
	if (s == "gorillas" || s == "gorilla") return GORILLAS;
	if (s == "patas") return PATAS;
	throw std::runtime_error("unknown codec " + s);
}

struct Out {
	std::vector<uint8_t> b;
	void put_bytes(const void* d, size_t n) {
		const auto* p = reinterpret_cast<const uint8_t*>(d);
		b.insert(b.end(), p, p + n);
	}
	template <class T> void put(const T& v) { put_bytes(&v, sizeof(T)); }
};

using F = alp_bench::ChimpConstants::Flags;
using G = alp_bench::GorillasConstants::Flags;

template <class W> struct Enc {
	// scratch buffers (generously sized; the codecs write without bounds checks)
	std::vector<uint8_t>  data = std::vector<uint8_t>(VS * 16 + PAD, 0);
	std::vector<uint8_t>  flags = std::vector<uint8_t>(VS + PAD, 0);
	std::vector<uint8_t>  lz = std::vector<uint8_t>(VS * 4 + PAD, 0);
	std::vector<uint16_t> packed = std::vector<uint16_t>(VS + PAD, 0);

	void column(Codec c, const W* x, size_t n, Out& o) {
		// fresh codec states per column (zero-initialised ring buffers), Reset() per vector as in the publication
		std::unique_ptr<alp_bench::ChimpCompressionState<W, false>>        chimp;
		std::unique_ptr<alp_bench::Chimp128CompressionState<W, false>>     chimp128;
		std::unique_ptr<alp_bench::GorillasCompressionState<W, false>>     gor;
		std::unique_ptr<alp_bench::patas::PatasCompressionState<W, false>> pat;
		if (c == CHIMP) chimp = std::make_unique<alp_bench::ChimpCompressionState<W, false>>();
		if (c == CHIMP128) chimp128 = std::make_unique<alp_bench::Chimp128CompressionState<W, false>>();
		if (c == GORILLAS) gor = std::make_unique<alp_bench::GorillasCompressionState<W, false>>();
		if (c == PATAS) pat = std::make_unique<alp_bench::patas::PatasCompressionState<W, false>>();
		for (size_t off = 0; off < n; off += VS) {
			const size_t v = std::min(VS, n - off);
			const W*     p = x + off;
			if (c == CHIMP) {
				auto& st = *chimp;
				st.Reset();
				st.output.SetStream(data.data());
				st.leading_zero_buffer.SetBuffer(lz.data());
				st.flag_buffer.SetBuffer(flags.data());
				for (size_t i = 0; i < v; ++i) alp_bench::ChimpCompression<W, false>::Store(p[i], st);
				st.Flush();
				st.output.Flush();
				o.put_bytes(flags.data(), st.flag_buffer.BytesUsed());
				o.put_bytes(lz.data(), 3 * st.leading_zero_buffer.BlockCount());
				o.put_bytes(data.data(), st.output.BytesWritten());
			} else if (c == CHIMP128) {
				auto& st = *chimp128;
				st.Reset();
				st.output.SetStream(data.data());
				st.leading_zero_buffer.SetBuffer(lz.data());
				st.flag_buffer.SetBuffer(flags.data());
				st.packed_data_buffer.SetBuffer(packed.data());
				for (size_t i = 0; i < v; ++i) alp_bench::Chimp128Compression<W, false>::Store(p[i], st);
				st.Flush();
				st.output.Flush();
				o.put_bytes(flags.data(), st.flag_buffer.BytesUsed());
				o.put_bytes(lz.data(), 3 * st.leading_zero_buffer.BlockCount());
				o.put_bytes(packed.data(), st.packed_data_buffer.index * sizeof(uint16_t));
				o.put_bytes(data.data(), st.output.BytesWritten());
			} else if (c == GORILLAS) {
				auto& st = *gor;
				st.Reset();
				st.output.SetStream(data.data());
				st.flag_buffer.SetBuffer(flags.data());
				for (size_t i = 0; i < v; ++i) alp_bench::GorillasCompression<W, false>::Store(p[i], st);
				st.Flush();
				st.output.Flush();
				o.put_bytes(flags.data(), st.flag_buffer.BytesUsed());
				o.put_bytes(data.data(), st.output.BytesWritten());
			} else {
				auto& st = *pat;
				st.SetOutputBuffer(data.data());
				st.packed_data_buffer.SetBuffer(packed.data());
				st.Reset();
				for (size_t i = 0; i < v; ++i) alp_bench::patas::PatasCompression<W, false>::Store(p[i], st);
				o.put_bytes(packed.data(), st.packed_data_buffer.index * sizeof(uint16_t));
				o.put_bytes(data.data(), st.byte_writer.BytesWritten());
			}
		}
	}
};

template <class W> struct Dec {
	std::vector<F>                                      cflags = std::vector<F>(VS);
	std::vector<G>                                      gflags = std::vector<G>(VS);
	std::vector<uint8_t>                                lz_unpacked = std::vector<uint8_t>(VS + 8);
	std::vector<alp_bench::UnpackedData>                unpacked = std::vector<alp_bench::UnpackedData>(VS);
	std::vector<alp_bench::patas::PatasUnpackedValueStats> pstats = std::vector<alp_bench::patas::PatasUnpackedValueStats>(VS);
	std::vector<W>                                      tmp = std::vector<W>(VS);

	static size_t ceil_div(size_t a, size_t b) { return (a + b - 1) / b; }

	// p points into a buffer with >= PAD readable bytes after the end of the container
	size_t column(Codec c, uint8_t* p, size_t avail, size_t n, W* out) {
		size_t cur = 0;
		std::unique_ptr<alp_bench::ChimpDecompressionState<W>>    chimp;
		std::unique_ptr<alp_bench::Chimp128DecompressionState<W>> chimp128;
		std::unique_ptr<alp_bench::GorillasDecompressionState<W>> gor;
		if (c == CHIMP) chimp = std::make_unique<alp_bench::ChimpDecompressionState<W>>();
		if (c == CHIMP128) chimp128 = std::make_unique<alp_bench::Chimp128DecompressionState<W>>();
		if (c == GORILLAS) gor = std::make_unique<alp_bench::GorillasDecompressionState<W>>();
		auto need     = [&](size_t k) {
            if (cur + k > avail) throw std::runtime_error("truncated B6C1 container");
		};
		for (size_t off = 0; off < n; off += VS) {
			const size_t v = std::min(VS, n - off);
			W*           y = out + off;
			if (c == CHIMP || c == CHIMP128 || c == GORILLAS) {
				const size_t fb = ceil_div(v - 1, 4);
				need(fb);
				alp_bench::FlagBuffer<false> fbuf;
				fbuf.SetBuffer(p + cur);
				size_t n_lz = 0, n_trail = 0;
				if (c == GORILLAS) {
					gflags[0] = G::VALUE_IDENTICAL;
					for (size_t i = 0; i + 1 < v; ++i) gflags[1 + i] = static_cast<G>(fbuf.Extract());
				} else {
					cflags[0] = F::VALUE_IDENTICAL;  // first value has no flag
					for (size_t i = 0; i + 1 < v; ++i) {
						const auto f = static_cast<F>(fbuf.Extract());
						cflags[1 + i] = f;
						if (c == CHIMP) n_lz += (f == F::TRAILING_EXCEEDS_THRESHOLD || f == F::LEADING_ZERO_LOAD);
						else {
							n_lz += (f == F::LEADING_ZERO_LOAD);
							n_trail += (f == F::TRAILING_EXCEEDS_THRESHOLD);
						}
					}
				}
				cur += fb;
				if (c != GORILLAS) {
					const size_t blocks = ceil_div(n_lz, 8);
					need(3 * blocks);
					alp_bench::LeadingZeroBuffer<false> lzb;
					lzb.SetBuffer(p + cur);
					for (size_t i = 0; i < blocks * 8; ++i)
						lz_unpacked[i] = alp_bench::ChimpConstants::Decompression::LEADING_REPRESENTATION[lzb.Extract()];
					cur += 3 * blocks;
				}
				if (c == CHIMP128) {
					need(2 * n_trail);
					for (size_t i = 0; i < n_trail; ++i) {
						uint16_t pk;
						std::memcpy(&pk, p + cur + 2 * i, 2);
						alp_bench::PackedDataUtils<W>::Unpack(pk, unpacked[i]);
						if (unpacked[i].significant_bits == 0) unpacked[i].significant_bits = 64;  // as the publication
						unpacked[i].leading_zero =
						    alp_bench::ChimpConstants::Decompression::LEADING_REPRESENTATION[unpacked[i].leading_zero];
					}
					cur += 2 * n_trail;
				}
				uint32_t lz_idx = 0, up_idx = 0, bits = 0;
				if (c == CHIMP) {
					auto& st = *chimp;
					st.Reset();
					st.input.SetStream(p + cur);
					for (size_t i = 0; i < v; ++i)
						y[i] = alp_bench::ChimpDecompression<W>::Load(cflags[i], lz_unpacked.data(), lz_idx, st);
					bits = st.input.index;
				} else if (c == CHIMP128) {
					auto& st = *chimp128;
					st.Reset();
					st.input.SetStream(p + cur);
					for (size_t i = 0; i < v; ++i)
						y[i] = alp_bench::Chimp128Decompression<W>::Load(
						    cflags[i], lz_unpacked.data(), lz_idx, unpacked.data(), up_idx, st);
					bits = st.input.index;
				} else {
					auto& st = *gor;
					st.Reset();
					st.input.SetStream(p + cur);
					for (size_t i = 0; i < v; ++i) y[i] = alp_bench::GorillasDecompression<W>::Load(gflags[i], st);
					bits = st.input.index;
				}
				cur += ceil_div(bits, 8);
				need(0);
			} else {  // PATAS: decoded through the 64-bit path for both widths, exactly as the publication's
				      // bench_compression_ratio/patas.cpp does (its 32-bit ByteReader specialisation is never used there
				      // and needs DuckDB's exception sources, which the tree does not contain)
				need(2 * v);
				for (size_t i = 0; i < v; ++i) {
					uint16_t pk;
					std::memcpy(&pk, p + cur + 2 * i, 2);
					alp_bench::PackedDataUtils<uint64_t>::Unpack(pk,
					                                             reinterpret_cast<alp_bench::UnpackedData&>(pstats[i]));
				}
				cur += 2 * v;
				alp_bench::ByteReader br;
				br.SetStream(p + cur);
				y[0] = 0;
				for (size_t i = 0; i < v; ++i) {
					if (pstats[i].index_diff > i) throw std::runtime_error("bad Patas index");
					y[i] = static_cast<W>(alp_bench::patas::PatasDecompression<uint64_t>::DecompressValue(
					    br, pstats[i].significant_bytes, pstats[i].trailing_zeros,
					    static_cast<uint64_t>(y[i - pstats[i].index_diff])));
				}
				cur += br.Index();
				need(0);
			}
		}
		return cur;
	}
};

std::vector<uint8_t> read_file(const std::string& path, size_t& n) {
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) throw std::runtime_error("cannot open " + path);
	n = static_cast<size_t>(f.tellg());
	f.seekg(0);
	std::vector<uint8_t> d(n + PAD, 0);
	if (n) f.read(reinterpret_cast<char*>(d.data()), static_cast<std::streamsize>(n));
	if (!f) throw std::runtime_error("cannot read " + path);
	return d;
}

void write_file(const std::string& path, const void* d, size_t n) {
	std::ofstream f(path, std::ios::binary);
	f.write(reinterpret_cast<const char*>(d), static_cast<std::streamsize>(n));
	if (!f) throw std::runtime_error("cannot write " + path);
}

void encode_any(Codec c, int width, const uint8_t* raw, size_t nbytes, Out& o) {
	const char magic[4] = {'B', '6', 'C', '1'};
	o.put_bytes(magic, 4);
	o.put<uint8_t>(c);
	o.put<uint8_t>(static_cast<uint8_t>(width));
	if (width == 4) {
		if (nbytes % 4) throw std::runtime_error("input is not 4-byte aligned");
		const size_t n = nbytes / 4;
		o.put<uint64_t>(n);
		Enc<uint32_t> e;  // raw comes from operator new (>= 16-byte aligned)
		e.column(c, reinterpret_cast<const uint32_t*>(raw), n, o);
	} else if (width == 8) {
		if (nbytes % 8) throw std::runtime_error("input is not 8-byte aligned");
		const size_t n = nbytes / 8;
		o.put<uint64_t>(n);
		Enc<uint64_t> e;
		e.column(c, reinterpret_cast<const uint64_t*>(raw), n, o);
	} else {
		throw std::runtime_error("width must be 4 or 8");
	}
}

// buf must have >= PAD readable bytes beyond len. Fills out with count*width bytes.
void decode_any(uint8_t* buf, size_t len, std::vector<uint8_t>& out) {
	if (len < 14 || std::memcmp(buf, "B6C1", 4) != 0) throw std::runtime_error("bad B6C1 header");
	const Codec c     = static_cast<Codec>(buf[4]);
	const int   width = buf[5];
	uint64_t    n;
	std::memcpy(&n, buf + 6, 8);
	out.resize(n * static_cast<size_t>(width) + PAD);
	size_t used;
	if (width == 4) {
		Dec<uint32_t> d;
		used = d.column(c, buf + 14, len - 14, n, reinterpret_cast<uint32_t*>(out.data()));
	} else if (width == 8) {
		Dec<uint64_t> d;
		used = d.column(c, buf + 14, len - 14, n, reinterpret_cast<uint64_t*>(out.data()));
	} else {
		throw std::runtime_error("bad B6C1 width");
	}
	if (used != len - 14) throw std::runtime_error("B6C1 container length mismatch");
	out.resize(n * static_cast<size_t>(width));
}

double now_s() {
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int run_time(int argc, char** argv) {
	const Codec c      = codec_of(argv[2]);
	const int   warmup = std::stoi(argv[3]);
	const int   reps   = std::stoi(argv[4]);
	struct Col {
		int                  width;
		size_t               n;
		std::vector<uint8_t> raw;
		Out                  enc;
		std::vector<uint8_t> dec;
	};
	std::vector<Col> cols;
	size_t           raw_bytes = 0;
	for (int i = 5; i < argc; ++i) {
		std::string a = argv[i];
		Col         col;
		col.width = std::stoi(a.substr(0, a.find(':')));
		col.raw   = read_file(a.substr(a.find(':') + 1), col.n);
		raw_bytes += col.n;
		col.enc.b.reserve(col.n * 2 + 4096);
		cols.push_back(std::move(col));
	}
	std::vector<double> tc, td;
	for (int r = 0; r < warmup + reps; ++r) {
		const double t0 = now_s();
		for (auto& col : cols) {
			col.enc.b.clear();
			encode_any(c, col.width, col.raw.data(), col.n, col.enc);
		}
		const double t1 = now_s();
		if (r >= warmup) tc.push_back(t1 - t0);
	}
	for (auto& col : cols) {
		const size_t m = col.enc.b.size();
		col.enc.b.resize(m + PAD, 0);  // readable padding, outside the timed region
		col.enc.b.resize(m);
		col.dec.reserve(col.n + PAD);
	}
	for (int r = 0; r < warmup + reps; ++r) {
		const double t0 = now_s();
		for (auto& col : cols) decode_any(col.enc.b.data(), col.enc.b.size(), col.dec);
		const double t1 = now_s();
		if (r >= warmup) td.push_back(t1 - t0);
	}
	bool   exact = true;
	size_t bytes = 0;
	for (auto& col : cols) {
		bytes += col.enc.b.size();
		exact = exact && col.dec.size() == col.n && (col.n == 0 || std::memcmp(col.dec.data(), col.raw.data(), col.n) == 0);
	}
	std::cout << "{\"raw_bytes\":" << raw_bytes << ",\"bytes\":" << bytes << ",\"exact\":" << (exact ? "true" : "false")
	          << ",\"compress_s\":[";
	for (size_t i = 0; i < tc.size(); ++i) std::cout << (i ? "," : "") << tc[i];
	std::cout << "],\"decompress_s\":[";
	for (size_t i = 0; i < td.size(); ++i) std::cout << (i ? "," : "") << td[i];
	std::cout << "]}\n";
	return exact ? 0 : 3;
}

} // namespace

int main(int argc, char** argv) {
	std::cout.precision(9);
	try {
		const std::string mode = argc > 1 ? argv[1] : "";
		auto enc_one = [](Codec c, int width, const std::string& in, const std::string& outp) {
			size_t     n;
			const auto raw = read_file(in, n);
			Out        o;
			encode_any(c, width, raw.data(), n, o);
			write_file(outp, o.b.data(), o.b.size());
			std::cout << "{\"values\":" << n / static_cast<size_t>(width) << ",\"bytes\":" << o.b.size() << "}\n";
		};
		auto dec_one = [](const std::string& in, const std::string& outp) {
			size_t               n;
			auto                 c = read_file(in, n);
			std::vector<uint8_t> out;
			decode_any(c.data(), n, out);
			write_file(outp, out.data(), out.size());
		};
		auto split = [](const std::string& a) {  // "x:y[:z[:w]]" (Linux paths contain no ':')
			std::vector<std::string> v;
			size_t                   b = 0, e;
			while ((e = a.find(':', b)) != std::string::npos) {
				v.push_back(a.substr(b, e - b));
				b = e + 1;
			}
			v.push_back(a.substr(b));
			return v;
		};
		if (mode == "enc" && argc == 6) {
			enc_one(codec_of(argv[2]), std::stoi(argv[3]), argv[4], argv[5]);
			return 0;
		}
		if (mode == "dec" && argc == 4) {
			dec_one(argv[2], argv[3]);
			return 0;
		}
		if (mode == "encm" && argc >= 3) {  // encm <codec>:<w>:<in>:<out> ...  (one JSON line per job)
			for (int i = 2; i < argc; ++i) {
				const auto f = split(argv[i]);
				if (f.size() != 4) throw std::runtime_error("encm job must be <codec>:<w>:<in>:<out>");
				enc_one(codec_of(f[0]), std::stoi(f[1]), f[2], f[3]);
			}
			return 0;
		}
		if (mode == "decm" && argc >= 3) {  // decm <in>:<out> ...
			for (int i = 2; i < argc; ++i) {
				const auto f = split(argv[i]);
				if (f.size() != 2) throw std::runtime_error("decm job must be <in>:<out>");
				dec_one(f[0], f[1]);
			}
			return 0;
		}
		if (mode == "time" && argc >= 6) return run_time(argc, argv);
		std::cerr << "usage: b6_col enc <codec> <4|8> in.raw out.b6 | dec in.b6 out.raw | time <codec> <warmup> <reps> <4|8>:col.raw...\n";
		return 2;
	} catch (const std::exception& e) {
		std::cerr << "b6_col error: " << e.what() << "\n";
		return 1;
	}
}
