// B2 (PROTOCOL 3.2): per-column wrapper around the official ALP / ALP-RD library (cwida/ALP @31ca0ed, third_party/ALP).
// Encoder, decoder and Tier-A timing harness in one binary. Built by bench/native/build_native.sh (-O3, clang 18).
//
// Standalone unified f32/f64 wrapper (same ALP commit and encoder::init -> ALP/ALP-RD -> analyze_ffor/ffor sequence),
// commit, same call sequence: encoder::init per rowgroup -> ALP or ALP-RD; encode/analyze_ffor/ffor per vector),
// with three changes: (1) one template for f32/f64; (2) a separate decoder (dec mode, run as its own process);
// (3) a lean container: no redundant fields (per-vector counts, packed sizes, always-zero RD FOR bases are derived).
//
// Container "ALPC" (every byte needed to decode is stored; the archive size is the file size):
//   'A''L''P''C' | u8 width (4|8) | u64 count
//   rowgroups of alp::config::ROWGROUP_SIZE values; the last vector of the column may be partial (count derives it)
//   rowgroup: u8 scheme (alp::Scheme)
//     ALP   : per vector: u8 exp | u8 fac | u8 bw | u16 n_exc | ST base | packed[VS*bw/8] | u16 pos[n_exc] | PT exc[n_exc]
//     ALP_RD: u8 rbw | u8 lbw | u8 n_dict | u16 dict[n_dict];
//             per vector: u16 n_exc | packed_right[VS*rbw/8] | packed_left[VS*lbw/8] | u16 pos[n_exc] | u16 exc[n_exc]
//   A partial last vector is padded with its last valid value; exceptions at padding positions are not stored.
// Decoding of ALP vectors uses ALP's fused FALP kernel (generated::falp::fallback::scalar::falp), as in ALP's own tests.
//
// Usage:
//   alp_col enc <4|8> in.raw out.alpc        -> stdout JSON {values,bytes,alp_rowgroups,alprd_rowgroups,vectors,exceptions}
//   alp_col dec in.alpc out.raw              -> writes the decoded words (little-endian, raw)
//   alp_col encm <4|8>:in.raw:out.alpc ...   /  alp_col decm in.alpc:out.raw ...   (several columns per process)
//   alp_col time <warmup> <reps> <4|8>:col.raw [...]   (Tier A: in-memory, single thread; pin with taskset outside)
//        -> stdout JSON {raw_bytes, bytes, exact, compress_s:[...], decompress_s:[...]}; every rep codes all columns.
#include "alp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t VS  = alp::config::VECTOR_SIZE;
constexpr size_t RGS = alp::config::ROWGROUP_SIZE;

struct Stats {
	uint64_t alp_rowgroups = 0, rd_rowgroups = 0, vectors = 0, exceptions = 0;
};

struct Out {
	std::vector<uint8_t> b;
	template <class T> void put(const T& v) {
		const auto* p = reinterpret_cast<const uint8_t*>(&v);
		b.insert(b.end(), p, p + sizeof(T));
	}
	void put_bytes(const void* d, size_t n) {
		const auto* p = reinterpret_cast<const uint8_t*>(d);
		b.insert(b.end(), p, p + n);
	}
};

struct In {
	const uint8_t* p;
	size_t         n, c = 0;
	template <class T> T get() {
		if (c + sizeof(T) > n) throw std::runtime_error("truncated ALPC container");
		T v;
		std::memcpy(&v, p + c, sizeof(T));
		c += sizeof(T);
		return v;
	}
	void get_bytes(void* d, size_t k) {
		if (c + k > n) throw std::runtime_error("truncated ALPC container bytes");
		std::memcpy(d, p + c, k);
		c += k;
	}
};

template <class PT> struct Codec {
	using UT = typename alp::inner_t<PT>::ut;
	using ST = typename alp::inner_t<PT>::st;

	static void enc_alp_rowgroup(const PT* rg, size_t cnt, alp::state<PT>& st, Out& o, Stats& s) {
		alignas(64) std::array<PT, VS> in {}, exc {};
		alignas(64) std::array<uint16_t, VS> pos {};
		alignas(64) std::array<ST, VS> enc {}, packed {};
		const size_t nvec = (cnt + VS - 1) / VS;
		for (size_t v = 0; v < nvec; ++v) {
			const size_t off   = v * VS;
			const size_t valid = std::min(VS, cnt - off);
			std::copy_n(rg + off, valid, in.begin());
			std::fill(in.begin() + valid, in.end(), rg[off + valid - 1]);
			uint16_t n_exc = 0;
			alp::encoder<PT>::encode(in.data(), exc.data(), pos.data(), &n_exc, enc.data(), st);
			ST base = 0;
			alp::encoder<PT>::analyze_ffor(enc.data(), st.bit_width, &base);
			ffor::ffor(enc.data(), packed.data(), st.bit_width, &base);
			uint16_t kept = 0;
			for (uint16_t j = 0; j < n_exc; ++j) {
				if (pos[j] < valid) {
					pos[kept] = pos[j];
					exc[kept] = exc[j];
					++kept;
				}
			}
			o.put<uint8_t>(st.exp);
			o.put<uint8_t>(st.fac);
			o.put<uint8_t>(st.bit_width);
			o.put<uint16_t>(kept);
			o.put<ST>(base);
			o.put_bytes(packed.data(), VS * static_cast<size_t>(st.bit_width) / 8);
			o.put_bytes(pos.data(), kept * sizeof(uint16_t));
			o.put_bytes(exc.data(), kept * sizeof(PT));
			s.vectors++;
			s.exceptions += kept;
		}
		s.alp_rowgroups++;
	}

	static void enc_rd_rowgroup(const PT* rg, size_t cnt, alp::state<PT>& st, PT* sample, Out& o, Stats& s) {
		alp::rd_encoder<PT>::init(rg, 0, cnt, sample, st);
		o.put<uint8_t>(st.right_bit_width);
		o.put<uint8_t>(st.left_bit_width);
		o.put<uint8_t>(st.actual_dictionary_size);
		o.put_bytes(st.left_parts_dict, st.actual_dictionary_size * sizeof(uint16_t));
		alignas(64) std::array<PT, VS> in {};
		alignas(64) std::array<uint16_t, VS> exc {}, pos {}, left {}, packed_left {};
		alignas(64) std::array<UT, VS> right {}, packed_right {};
		const size_t nvec = (cnt + VS - 1) / VS;
		for (size_t v = 0; v < nvec; ++v) {
			const size_t off   = v * VS;
			const size_t valid = std::min(VS, cnt - off);
			std::copy_n(rg + off, valid, in.begin());
			std::fill(in.begin() + valid, in.end(), rg[off + valid - 1]);
			uint16_t n_exc = 0;
			alp::rd_encoder<PT>::encode(in.data(), exc.data(), pos.data(), &n_exc, right.data(), left.data(), st);
			ffor::ffor(right.data(), packed_right.data(), st.right_bit_width, &st.right_for_base);
			ffor::ffor(left.data(), packed_left.data(), st.left_bit_width, &st.left_for_base);
			uint16_t kept = 0;
			for (uint16_t j = 0; j < n_exc; ++j) {
				if (pos[j] < valid) {
					pos[kept] = pos[j];
					exc[kept] = exc[j];
					++kept;
				}
			}
			o.put<uint16_t>(kept);
			o.put_bytes(packed_right.data(), VS * static_cast<size_t>(st.right_bit_width) / 8);
			o.put_bytes(packed_left.data(), VS * static_cast<size_t>(st.left_bit_width) / 8);
			o.put_bytes(pos.data(), kept * sizeof(uint16_t));
			o.put_bytes(exc.data(), kept * sizeof(uint16_t));
			s.vectors++;
			s.exceptions += kept;
		}
		s.rd_rowgroups++;
	}

	static void encode(const PT* data, size_t n, Out& o, Stats& s) {
		const char magic[4] = {'A', 'L', 'P', 'C'};
		o.put_bytes(magic, 4);
		o.put<uint8_t>(sizeof(PT));
		o.put<uint64_t>(n);
		alignas(64) static thread_local PT sample[RGS];
		for (size_t off = 0; off < n; off += RGS) {
			const size_t   cnt = std::min(RGS, n - off);
			alp::state<PT> st;
			alp::encoder<PT>::init(data + off, 0, cnt, sample, st);
			o.put<uint8_t>(static_cast<uint8_t>(st.scheme));
			if (st.scheme == alp::Scheme::ALP) {
				enc_alp_rowgroup(data + off, cnt, st, o, s);
			} else if (st.scheme == alp::Scheme::ALP_RD) {
				enc_rd_rowgroup(data + off, cnt, st, sample, o, s);
			} else {
				throw std::runtime_error("ALP encoder selected an invalid scheme");
			}
		}
	}

	// Decodes the body after the header; writes n values to out.
	static void decode(In& in, size_t n, PT* out) {
		alignas(64) std::array<ST, VS> packed {};
		alignas(64) std::array<PT, VS> dec {}, exc {};
		alignas(64) std::array<uint16_t, VS> pos {}, excl {}, packed_left {}, left {};
		alignas(64) std::array<UT, VS> packed_right {}, right {};
		for (size_t off = 0; off < n; off += RGS) {
			const size_t cnt    = std::min(RGS, n - off);
			const auto   scheme = static_cast<alp::Scheme>(in.get<uint8_t>());
			const size_t nvec   = (cnt + VS - 1) / VS;
			if (scheme == alp::Scheme::ALP) {
				for (size_t v = 0; v < nvec; ++v) {
					const size_t   valid = std::min(VS, cnt - v * VS);
					const uint8_t  e     = in.get<uint8_t>();
					const uint8_t  f     = in.get<uint8_t>();
					const uint8_t  bw    = in.get<uint8_t>();
					const uint16_t n_exc = in.get<uint16_t>();
					const ST       base  = in.get<ST>();
					if (bw > sizeof(ST) * 8 || n_exc > VS) throw std::runtime_error("bad ALP vector header");
					in.get_bytes(packed.data(), VS * static_cast<size_t>(bw) / 8);
					in.get_bytes(pos.data(), n_exc * sizeof(uint16_t));
					in.get_bytes(exc.data(), n_exc * sizeof(PT));
					generated::falp::fallback::scalar::falp(packed.data(), dec.data(), bw, &base, f, e);
					alp::decoder<PT>::patch_exceptions(dec.data(), exc.data(), pos.data(), &n_exc);
					std::copy_n(dec.begin(), valid, out + off + v * VS);
				}
			} else if (scheme == alp::Scheme::ALP_RD) {
				alp::state<PT> st;
				st.scheme                 = alp::Scheme::ALP_RD;
				st.right_bit_width        = in.get<uint8_t>();
				st.left_bit_width         = in.get<uint8_t>();
				st.actual_dictionary_size = in.get<uint8_t>();
				if (st.actual_dictionary_size > alp::config::MAX_RD_DICTIONARY_SIZE)
					throw std::runtime_error("bad ALP-RD dictionary");
				in.get_bytes(st.left_parts_dict, st.actual_dictionary_size * sizeof(uint16_t));
				const UT       zero_r = 0;
				const uint16_t zero_l = 0;
				for (size_t v = 0; v < nvec; ++v) {
					const size_t valid = std::min(VS, cnt - v * VS);
					uint16_t     n_exc = in.get<uint16_t>();
					if (n_exc > VS) throw std::runtime_error("bad ALP-RD vector header");
					in.get_bytes(packed_right.data(), VS * static_cast<size_t>(st.right_bit_width) / 8);
					in.get_bytes(packed_left.data(), VS * static_cast<size_t>(st.left_bit_width) / 8);
					in.get_bytes(pos.data(), n_exc * sizeof(uint16_t));
					in.get_bytes(excl.data(), n_exc * sizeof(uint16_t));
					unffor::unffor(packed_right.data(), right.data(), st.right_bit_width, &zero_r);
					unffor::unffor(packed_left.data(), left.data(), st.left_bit_width, &zero_l);
					alp::rd_encoder<PT>::decode(
					    dec.data(), right.data(), left.data(), excl.data(), pos.data(), &n_exc, st);
					std::copy_n(dec.begin(), valid, out + off + v * VS);
				}
			} else {
				throw std::runtime_error("invalid scheme in ALPC container");
			}
		}
	}
};

std::vector<uint8_t> read_file(const std::string& path) {
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) throw std::runtime_error("cannot open " + path);
	const auto n = static_cast<size_t>(f.tellg());
	f.seekg(0);
	std::vector<uint8_t> d(n + 64, 0);  // zero tail padding
	d.resize(n);
	if (n) f.read(reinterpret_cast<char*>(d.data()), static_cast<std::streamsize>(n));
	if (!f) throw std::runtime_error("cannot read " + path);
	return d;
}

void write_file(const std::string& path, const void* d, size_t n) {
	std::ofstream f(path, std::ios::binary);
	f.write(reinterpret_cast<const char*>(d), static_cast<std::streamsize>(n));
	if (!f) throw std::runtime_error("cannot write " + path);
}

void encode_any(int width, const std::vector<uint8_t>& raw, Out& o, Stats& s) {
	if (width == 4) {
		if (raw.size() % 4) throw std::runtime_error("input is not f32 aligned");
		Codec<float>::encode(reinterpret_cast<const float*>(raw.data()), raw.size() / 4, o, s);
	} else if (width == 8) {
		if (raw.size() % 8) throw std::runtime_error("input is not f64 aligned");
		Codec<double>::encode(reinterpret_cast<const double*>(raw.data()), raw.size() / 8, o, s);
	} else {
		throw std::runtime_error("width must be 4 or 8");
	}
}

// Returns width; fills out (resized to count*width bytes).
int decode_any(const uint8_t* p, size_t n, std::vector<uint8_t>& out) {
	In in {p, n};
	char magic[4];
	in.get_bytes(magic, 4);
	if (std::memcmp(magic, "ALPC", 4) != 0) throw std::runtime_error("bad ALPC magic");
	const int      width = in.get<uint8_t>();
	const uint64_t cnt   = in.get<uint64_t>();
	out.resize(cnt * static_cast<size_t>(width));
	if (width == 4) {
		Codec<float>::decode(in, cnt, reinterpret_cast<float*>(out.data()));
	} else if (width == 8) {
		Codec<double>::decode(in, cnt, reinterpret_cast<double*>(out.data()));
	} else {
		throw std::runtime_error("bad ALPC width");
	}
	if (in.c != n) throw std::runtime_error("ALPC container has trailing bytes");
	return width;
}

double now_s() {
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int run_time(int argc, char** argv) {
	const int warmup = std::stoi(argv[2]);
	const int reps   = std::stoi(argv[3]);
	struct Col {
		int                  width;
		std::vector<uint8_t> raw;
		Out                  enc;
		std::vector<uint8_t> dec;
	};
	std::vector<Col> cols;
	size_t           raw_bytes = 0;
	for (int i = 4; i < argc; ++i) {
		std::string a = argv[i];
		Col         c;
		c.width = std::stoi(a.substr(0, a.find(':')));
		c.raw   = read_file(a.substr(a.find(':') + 1));
		raw_bytes += c.raw.size();
		c.enc.b.reserve(c.raw.size() * 2 + 4096);
		cols.push_back(std::move(c));
	}
	std::vector<double> tc, td;
	for (int r = 0; r < warmup + reps; ++r) {
		const double t0 = now_s();
		for (auto& c : cols) {
			Stats s;
			c.enc.b.clear();
			encode_any(c.width, c.raw, c.enc, s);
		}
		const double t1 = now_s();
		if (r >= warmup) tc.push_back(t1 - t0);
	}
	for (auto& c : cols) {
		c.enc.b.reserve(c.enc.b.size() + 64);
		c.dec.reserve(c.raw.size() + 64);
	}
	for (int r = 0; r < warmup + reps; ++r) {
		const double t0 = now_s();
		for (auto& c : cols) decode_any(c.enc.b.data(), c.enc.b.size(), c.dec);
		const double t1 = now_s();
		if (r >= warmup) td.push_back(t1 - t0);
	}
	bool   exact = true;
	size_t bytes = 0;
	for (auto& c : cols) {
		bytes += c.enc.b.size();
		exact = exact && c.dec.size() == c.raw.size() &&
		        (c.raw.empty() || std::memcmp(c.dec.data(), c.raw.data(), c.raw.size()) == 0);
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
		auto enc_one = [](int width, const std::string& in, const std::string& outp) {
			const auto raw = read_file(in);
			Out        o;
			Stats      s;
			encode_any(width, raw, o, s);
			write_file(outp, o.b.data(), o.b.size());
			std::cout << "{\"values\":" << raw.size() / static_cast<size_t>(width) << ",\"bytes\":" << o.b.size()
			          << ",\"alp_rowgroups\":" << s.alp_rowgroups << ",\"alprd_rowgroups\":" << s.rd_rowgroups
			          << ",\"vectors\":" << s.vectors << ",\"exceptions\":" << s.exceptions << "}\n";
		};
		auto dec_one = [](const std::string& in, const std::string& outp) {
			const auto           c = read_file(in);
			std::vector<uint8_t> out;
			decode_any(c.data(), c.size(), out);
			write_file(outp, out.data(), out.size());
		};
		auto split = [](const std::string& a) {  // "x:y[:z]" (Linux paths contain no ':')
			std::vector<std::string> v;
			size_t                   b = 0, e;
			while ((e = a.find(':', b)) != std::string::npos) {
				v.push_back(a.substr(b, e - b));
				b = e + 1;
			}
			v.push_back(a.substr(b));
			return v;
		};
		if (mode == "enc" && argc == 5) {
			enc_one(std::stoi(argv[2]), argv[3], argv[4]);
			return 0;
		}
		if (mode == "dec" && argc == 4) {
			dec_one(argv[2], argv[3]);
			return 0;
		}
		if (mode == "encm" && argc >= 3) {  // encm <w>:<in>:<out> ...  (one JSON line per column)
			for (int i = 2; i < argc; ++i) {
				const auto f = split(argv[i]);
				if (f.size() != 3) throw std::runtime_error("encm job must be <w>:<in>:<out>");
				enc_one(std::stoi(f[0]), f[1], f[2]);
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
		if (mode == "time" && argc >= 5) return run_time(argc, argv);
		std::cerr << "usage: alp_col enc <4|8> in.raw out.alpc | dec in.alpc out.raw | time <warmup> <reps> <4|8>:col.raw...\n";
		return 2;
	} catch (const std::exception& e) {
		std::cerr << "alp_col error: " << e.what() << "\n";
		return 1;
	}
}
