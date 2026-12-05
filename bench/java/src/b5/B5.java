package b5;

import algorithms.AlgorithmsManager;
import algorithms.Decoder;
import algorithms.Encoder;
import org.urbcomp.startdb.compress.elf.compressor.ElfCompressor;
import org.urbcomp.startdb.compress.elf.compressor32.ElfCompressor32;
import org.urbcomp.startdb.compress.elf.decompressor.ElfDecompressor;
import org.urbcomp.startdb.compress.elf.decompressor32.ElfDecompressor32;
import org.urbcomp.startdb.compress.elf.xorcompressor.ElfXORCompressor;
import org.urbcomp.startdb.compress.elf.xorcompressor.ElfXORCompressor32;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * B5 harness (PROTOCOL 3.2): the Java bundle of the DeXOR repo (baselines/src/DeXOR @ 06128b3; Gorilla, Chimp,
 * Chimp128, Elf, Elf+, Camel, DeXOR, ALP-Java), plus the official Elf repo (baselines/src/elf @ 64e0d60) as a
 * cross-check ("elfofficial": its single-precision path for f32 columns, its double path for f64 columns, in the
 * official test harness' blocks of 1000 values).
 *
 * The codecs are driven through the bundle's own factory (AlgorithmsManager, data type "double", default settings,
 * no config file). f32 columns are widened to f64 by the caller for the bundle (the bundle supports double only).
 *
 * I/O layer: the bundle's StreamWriter/StreamReader append/re-open a file for every KiB (measured: whole-column
 * use is infeasible on this Windows machine). Archives are therefore produced and decoded through MemStreamWriter /
 * MemStreamReader (same bit packing, byte array instead of file), injected into the bundle's Encoder.out /
 * Decoder.in fields; the codec logic is untouched. Every column also runs its first STOCK_PREFIX values through the
 * bundle's own file writer and reader, and the result reports whether bytes and words agree.
 *
 * Commands
 *   encode   MANIFEST OUTDIR CODECS WARMUP RESULT_JSON
 *            For every float column (outer loop) and codec (inner loop): WARMUP JIT warm-up encodes in this JVM,
 *            then the encode whose bytes are stored ("deterministic" = all WARMUP+1 encodes gave the same bytes).
 *            Writes OUTDIR/CODEC.flt = for each column: uvarint(len) + stream (bundle), or, for elfofficial, a
 *            column stream made of blocks of 1000 values, each uvarint(len) + block bytes.
 *   decode   CODEC CONTAINER TYPES N OUTDIR RESULT_JSON
 *            Run in a separate JVM. TYPES = comma list of f|d per float column. Decodes every column and writes
 *            OUTDIR/col_<i>.bin (bundle: LE f64; elfofficial: LE f32 for f columns, LE f64 for d columns); the
 *            caller compares the words bitwise. Also decodes the first STOCK_PREFIX values with the bundle's reader.
 *   timing   MANIFEST CODECS WARMUP REPS SCRATCHDIR RESULT_JSON
 *            Single thread, in-memory input and output (I/O excluded), WARMUP untimed + REPS timed repetitions of
 *            [encode all float columns] and [decode all float columns]; every repetition is checked bitwise.
 *   selftest SCRATCHDIR   small synthetic arrays through every codec (identity of writers/readers, exactness).
 *
 * MANIFEST: one line per float column: idx TAB type(f|d) TAB n TAB path_f64 TAB path_native (LE raw files).
 */
public final class B5 {
    static final String[] BUNDLE_KEYS = {"gorilla", "chimp", "chimp128", "elf", "elfplus", "camel", "dexor", "alpjava"};
    static final String[] BUNDLE_NAMES = {"Gorilla", "Chimp", "Chimp128", "Elf", "ElfPlus", "Camel", "DeXOR", "ALP"};
    static final String ELF_OFFICIAL = "elfofficial";
    static final int ELF_BLOCK = 1000;      // official Elf test harness: FileReader.DEFAULT_BLOCK_SIZE
    static final int ELF32_BUF = 5000;      // ElfXORCompressor32: new byte[5000]
    static final int ELF64_BUF = 10000;     // ElfXORCompressor:   new byte[10000]
    static final int STOCK_PREFIX = 2048;   // values per column also run through the bundle's own file writer/reader

    static final Field ENC_OUT = field(Encoder.class, "out");
    static final Field DEC_IN = field(Decoder.class, "in");
    static final Field ELF32_XOR = field(ElfCompressor32.class, "xorCompressor32");
    static final Field ELF64_XOR = field(ElfCompressor.class, "xorCompressor");

    static Field field(Class<?> c, String name) {
        try {
            Field f = c.getDeclaredField(name);
            f.setAccessible(true);
            return f;
        } catch (NoSuchFieldException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    static String bundleName(String key) {
        for (int i = 0; i < BUNDLE_KEYS.length; i++) if (BUNDLE_KEYS[i].equals(key)) return BUNDLE_NAMES[i];
        return null;
    }

    // ------------------------------------------------------------------ columns and I/O helpers
    static final class Col {
        int idx;
        char type;   // 'f' (f32 source, widened for the bundle) or 'd' (f64 source)
        int n;
        double[] v64;  // widened / native f64 values (bundle input)
        float[] v32;   // native f32 values (elfofficial input for 'f' columns)
    }

    static List<String[]> readManifest(String path) throws IOException {
        List<String[]> rows = new ArrayList<>();
        for (String line : Files.readAllLines(Paths.get(path), StandardCharsets.UTF_8)) {
            if (line.trim().isEmpty()) continue;
            rows.add(line.split("\t"));
        }
        return rows;
    }

    static Col loadCol(String[] m, boolean need64, boolean need32) throws IOException {
        Col c = new Col();
        c.idx = Integer.parseInt(m[0]);
        c.type = m[1].charAt(0);
        c.n = Integer.parseInt(m[2]);
        if (need64) c.v64 = readF64(m[3], c.n);
        if (need32 && c.type == 'f') c.v32 = readF32(m[4], c.n);
        return c;
    }

    static double[] readF64(String path, int n) throws IOException {
        byte[] b = Files.readAllBytes(Paths.get(path));
        if (b.length != 8L * n) throw new IOException("size mismatch " + path + ": " + b.length + " != 8*" + n);
        double[] v = new double[n];
        ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer().get(v);
        return v;
    }

    static float[] readF32(String path, int n) throws IOException {
        byte[] b = Files.readAllBytes(Paths.get(path));
        if (b.length != 4L * n) throw new IOException("size mismatch " + path + ": " + b.length + " != 4*" + n);
        float[] v = new float[n];
        ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(v);
        return v;
    }

    static void writeF64(Path p, double[] v) throws IOException {
        ByteBuffer bb = ByteBuffer.allocate(8 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        bb.asDoubleBuffer().put(v);
        Files.write(p, bb.array());
    }

    static void writeF32(Path p, float[] v) throws IOException {
        ByteBuffer bb = ByteBuffer.allocate(4 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        bb.asFloatBuffer().put(v);
        Files.write(p, bb.array());
    }

    static void putUvarint(OutputStream os, long x) throws IOException {
        while (true) {
            int b = (int) (x & 0x7F);
            x >>>= 7;
            if (x != 0) os.write(b | 0x80);
            else {
                os.write(b);
                return;
            }
        }
    }

    static long getUvarint(byte[] a, int[] pos) {
        long x = 0;
        int s = 0;
        while (true) {
            if (pos[0] >= a.length) throw new IllegalStateException("truncated uvarint");
            int b = a[pos[0]++] & 0xFF;
            x |= ((long) (b & 0x7F)) << s;
            if ((b & 0x80) == 0) return x;
            s += 7;
            if (s > 63) throw new IllegalStateException("bad uvarint");
        }
    }

    static byte[] take(byte[] a, int[] pos) {
        long len = getUvarint(a, pos);
        if (len < 0 || pos[0] + len > a.length) throw new IllegalStateException("truncated section");
        byte[] r = Arrays.copyOfRange(a, pos[0], (int) (pos[0] + len));
        pos[0] += (int) len;
        return r;
    }

    static boolean sameBits(double[] a, double[] b) {
        if (a.length != b.length) return false;
        for (int i = 0; i < a.length; i++)
            if (Double.doubleToRawLongBits(a[i]) != Double.doubleToRawLongBits(b[i])) return false;
        return true;
    }

    static boolean sameBits(float[] a, float[] b) {
        if (a.length != b.length) return false;
        for (int i = 0; i < a.length; i++)
            if (Float.floatToRawIntBits(a[i]) != Float.floatToRawIntBits(b[i])) return false;
        return true;
    }

    static String esc(String s) {
        if (s == null) return "null";
        StringBuilder b = new StringBuilder("\"");
        for (char ch : s.toCharArray()) {
            if (ch == '"' || ch == '\\') b.append('\\').append(ch);
            else if (ch < 0x20) b.append(String.format("\\u%04x", (int) ch));
            else b.append(ch);
        }
        return b.append('"').toString();
    }

    static String jvmInfo() {
        return "{\"java_version\":" + esc(System.getProperty("java.version"))
                + ",\"vm\":" + esc(System.getProperty("java.vm.name") + " " + System.getProperty("java.vm.version"))
                + ",\"vendor\":" + esc(System.getProperty("java.vendor"))
                + ",\"os\":" + esc(System.getProperty("os.name") + " " + System.getProperty("os.arch"))
                + ",\"available_processors\":" + Runtime.getRuntime().availableProcessors() + "}";
    }

    static String errString(Throwable t) {
        String s = t.getClass().getSimpleName() + ": " + t.getMessage();
        StackTraceElement[] st = t.getStackTrace();
        if (st.length > 0) s += " @ " + st[0];
        return s;
    }

    // ------------------------------------------------------------------ bundle codecs
    static byte[] bundleEncodeMem(String name, double[] v) throws Exception {
        Encoder enc = AlgorithmsManager.getEncoder("double", name, "<memory>");
        MemStreamWriter w = new MemStreamWriter(v.length * 4 + 4096);  // grows by doubling
        ENC_OUT.set(enc, w);
        for (double x : v) enc.encode(x);
        enc.close();
        enc.flush();
        return w.toByteArray();
    }

    static byte[] bundleEncodeStock(String name, double[] v, Path tmp) throws Exception {
        Files.deleteIfExists(tmp);
        Encoder enc = AlgorithmsManager.getEncoder("double", name, tmp.toString());
        for (double x : v) enc.encode(x);
        enc.close();
        enc.flush();
        byte[] b = Files.exists(tmp) ? Files.readAllBytes(tmp) : new byte[0];
        Files.deleteIfExists(tmp);
        return b;
    }

    static double[] bundleDecodeStock(String name, byte[] stream, int n, Path tmp) throws Exception {
        Files.write(tmp, stream);
        Decoder dec = AlgorithmsManager.getDecoder("double", name, tmp.toString());
        double[] o = new double[n];
        for (int i = 0; i < n; i++) o[i] = dec.decodeDouble();
        Files.deleteIfExists(tmp);
        return o;
    }

    static Decoder bundleMemDecoder(String name, byte[] stream, String dummy) throws Exception {
        Decoder dec = AlgorithmsManager.getDecoder("double", name, dummy);
        DEC_IN.set(dec, new MemStreamReader(dummy, stream));
        return dec;
    }

    static double[] bundleDecodeMem(String name, byte[] stream, int n, String dummy) throws Exception {
        Decoder dec = bundleMemDecoder(name, stream, dummy);
        double[] o = new double[n];
        for (int i = 0; i < n; i++) o[i] = dec.decodeDouble();
        return o;
    }

    // ------------------------------------------------------------------ official Elf (blocks of 1000)
    static byte[] elf32Block(float[] v, int s, int e) throws Exception {
        ElfCompressor32 c = new ElfCompressor32();
        for (int i = s; i < e; i++) c.addValue(v[i]);
        c.close();
        long bits = ((ElfXORCompressor32) ELF32_XOR.get(c)).getOutputStream().writtenBits();
        byte[] buf = c.getBytes();
        int nb = (int) ((bits + 7) / 8);
        if (nb > buf.length) throw new IllegalStateException("official Elf32 block buffer overflow: " + nb + " > " + buf.length);
        return Arrays.copyOf(buf, nb);
    }

    static byte[] elf64Block(double[] v, int s, int e) throws Exception {
        ElfCompressor c = new ElfCompressor();
        for (int i = s; i < e; i++) c.addValue(v[i]);
        c.close();
        long bits = ((ElfXORCompressor) ELF64_XOR.get(c)).getOutputStream().writtenBits();
        byte[] buf = c.getBytes();
        int nb = (int) ((bits + 7) / 8);
        if (nb > buf.length) throw new IllegalStateException("official Elf64 block buffer overflow: " + nb + " > " + buf.length);
        return Arrays.copyOf(buf, nb);
    }

    /** Blocks of 1000 values: uvarint(len) + block bytes, per block. */
    static byte[] elfOfficialEncode(Col c) throws Exception {
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        for (int s = 0; s < c.n; s += ELF_BLOCK) {
            int e = Math.min(c.n, s + ELF_BLOCK);
            byte[] b = c.type == 'f' ? elf32Block(c.v32, s, e) : elf64Block(c.v64, s, e);
            putUvarint(bos, b.length);
            bos.write(b);
        }
        return bos.toByteArray();
    }

    /** Decodes one column stream; block bytes are zero-padded to the official buffer size, as getBytes() returns. */
    static Object elfOfficialDecode(byte[] stream, char type, int n) {
        int[] pos = {0};
        float[] o32 = type == 'f' ? new float[n] : null;
        double[] o64 = type == 'f' ? null : new double[n];
        int k = 0;
        for (int s = 0; s < n; s += ELF_BLOCK) {
            int expect = Math.min(ELF_BLOCK, n - s);
            byte[] blk = take(stream, pos);
            if (type == 'f') {
                List<Float> vals = new ElfDecompressor32(Arrays.copyOf(blk, Math.max(blk.length, ELF32_BUF))).decompress();
                if (vals.size() != expect) throw new IllegalStateException("Elf32 block count " + vals.size() + " != " + expect);
                for (Float f : vals) o32[k++] = f;
            } else {
                List<Double> vals = new ElfDecompressor(Arrays.copyOf(blk, Math.max(blk.length, ELF64_BUF))).decompress();
                if (vals.size() != expect) throw new IllegalStateException("Elf64 block count " + vals.size() + " != " + expect);
                for (Double d : vals) o64[k++] = d;
            }
        }
        if (pos[0] != stream.length) throw new IllegalStateException("trailing bytes in elfofficial stream");
        return type == 'f' ? o32 : o64;
    }

    // ------------------------------------------------------------------ commands
    /** Bundle-I/O cross-check on a column prefix: the bundle's own file writer/reader (they re-open the file for
     *  every KiB, far too slow for whole columns here) against the in-memory writer/reader used for the archive. */
    static String stockPrefixCheck(String name, double[] v, int k, Path tmp, String dummy) throws Exception {
        double[] p = Arrays.copyOf(v, Math.min(k, v.length));
        byte[] mem = bundleEncodeMem(name, p);
        byte[] stock = bundleEncodeStock(name, p, tmp);
        double[] ds = bundleDecodeStock(name, stock, p.length, tmp);
        double[] dm = bundleDecodeMem(name, stock, p.length, dummy);
        return "{\"k\":" + p.length + ",\"writer_identical\":" + Arrays.equals(mem, stock)
                + ",\"reader_identical\":" + sameBits(ds, dm) + ",\"stock_exact\":" + sameBits(ds, p) + "}";
    }

    /** CODECS = comma list of key or key@w (w overrides WARMUP for that codec). */
    static void encode(String manifest, String outdir, String codecList, int warmupDefault, String result) throws Exception {
        String[] spec = codecList.split(",");
        String[] codecs = new String[spec.length];
        Map<String, Integer> warmOf = new LinkedHashMap<>();
        for (int i = 0; i < spec.length; i++) {
            String[] kw = spec[i].split("@");
            codecs[i] = kw[0];
            warmOf.put(kw[0], kw.length > 1 ? Integer.parseInt(kw[1]) : warmupDefault);
        }
        Path od = Paths.get(outdir);
        Files.createDirectories(od);
        List<String[]> man = readManifest(manifest);
        boolean anyBundle = false, anyElf = false;
        for (String k : codecs) {
            if (k.equals(ELF_OFFICIAL)) anyElf = true;
            else if (bundleName(k) != null) anyBundle = true;
            else throw new IllegalArgumentException("unknown codec " + k);
        }
        Map<String, ByteArrayOutputStream> cont = new LinkedHashMap<>();
        Map<String, StringBuilder> colsJson = new LinkedHashMap<>();
        Map<String, String> error = new LinkedHashMap<>();
        for (String k : codecs) {
            cont.put(k, new ByteArrayOutputStream());
            colsJson.put(k, new StringBuilder());
            error.put(k, null);
        }
        Path tmp = od.resolve("_stock_tmp.bin");
        Path dummyP = od.resolve("_dummy_empty.bin");
        Files.write(dummyP, new byte[0]);
        for (String[] m : man) {
            Col c = loadCol(m, anyBundle || anyElf, anyElf);
            for (String k : codecs) {
                if (error.get(k) != null) continue;
                try {
                    boolean elf = k.equals(ELF_OFFICIAL);
                    String name = elf ? null : bundleName(k);
                    byte[] stored = null, first = null;
                    boolean deterministic = true;
                    int warmup = warmOf.get(k);
                    int[] warmLens = new int[warmup];
                    for (int w = 0; w <= warmup; w++) {  // `warmup` JIT iterations, then the encode that is stored
                        byte[] b = elf ? elfOfficialEncode(c) : bundleEncodeMem(name, c.v64);
                        if (w < warmup) warmLens[w] = b.length;
                        if (first == null) first = b;
                        else deterministic &= Arrays.equals(first, b);
                        stored = b;
                    }
                    long t0 = System.nanoTime();
                    String prefix = elf ? "null" : stockPrefixCheck(name, c.v64, STOCK_PREFIX, tmp, dummyP.toString());
                    long t1 = System.nanoTime();
                    putUvarint(cont.get(k), stored.length);
                    cont.get(k).write(stored);
                    StringBuilder sb = colsJson.get(k);
                    if (sb.length() > 0) sb.append(',');
                    sb.append("{\"idx\":").append(c.idx).append(",\"type\":\"").append(c.type).append("\",\"n\":").append(c.n)
                            .append(",\"bytes\":").append(stored.length).append(",\"deterministic\":").append(deterministic)
                            .append(",\"warmup_bytes\":").append(Arrays.toString(warmLens))
                            .append(",\"stock_prefix\":").append(prefix)
                            .append(",\"stock_check_s\":").append((t1 - t0) / 1e9).append('}');
                } catch (Throwable t) {
                    error.put(k, "col " + c.idx + ": " + errString(t));
                }
            }
        }
        Files.deleteIfExists(dummyP);
        StringBuilder out = new StringBuilder("{\"jvm\":").append(jvmInfo()).append(",\"warmup_default\":").append(warmupDefault)
                .append(",\"stock_prefix_values\":").append(STOCK_PREFIX).append(",\"codecs\":{");
        boolean firstK = true;
        for (String k : codecs) {
            if (!firstK) out.append(',');
            firstK = false;
            byte[] b = cont.get(k).toByteArray();
            if (error.get(k) == null) Files.write(od.resolve(k + ".flt"), b);
            out.append(esc(k)).append(":{\"warmup\":").append(warmOf.get(k)).append(",\"bytes\":").append(error.get(k) == null ? b.length : -1)
                    .append(",\"error\":").append(esc(error.get(k)))
                    .append(",\"cols\":[").append(colsJson.get(k)).append("]}");
        }
        out.append("}}");
        Files.write(Paths.get(result), out.toString().getBytes(StandardCharsets.UTF_8));
    }

    static void decode(String codec, String container, String typesCsv, int n, String outdir, String result) throws Exception {
        Path od = Paths.get(outdir);
        Files.createDirectories(od);
        String[] types = typesCsv.isEmpty() ? new String[0] : typesCsv.split(",");
        byte[] a = Files.readAllBytes(Paths.get(container));
        int[] pos = {0};
        boolean prefixReaderIdentical = true;
        Path tmp = od.resolve("_stock_in.bin");
        Path dummy = od.resolve("_dummy_empty.bin");
        Files.write(dummy, new byte[0]);
        long t0 = System.nanoTime();
        for (int i = 0; i < types.length; i++) {
            char type = types[i].charAt(0);
            byte[] stream = take(a, pos);
            Path outp = od.resolve("col_" + i + ".bin");
            if (codec.equals(ELF_OFFICIAL)) {
                Object o = elfOfficialDecode(stream, type, n);
                if (type == 'f') writeF32(outp, (float[]) o);
                else writeF64(outp, (double[]) o);
            } else {
                String name = bundleName(codec);
                if (name == null) throw new IllegalArgumentException("unknown codec " + codec);
                double[] o = bundleDecodeMem(name, stream, n, dummy.toString());
                writeF64(outp, o);
                // cross-check: the bundle's own file reader on the same stored stream, first STOCK_PREFIX values
                int k = Math.min(n, STOCK_PREFIX);
                Files.write(tmp, stream);
                Decoder dec = AlgorithmsManager.getDecoder("double", name, tmp.toString());
                double[] ds = new double[k];
                for (int j = 0; j < k; j++) ds[j] = dec.decodeDouble();
                prefixReaderIdentical &= sameBits(ds, Arrays.copyOf(o, k));
                Files.deleteIfExists(tmp);
            }
        }
        long t1 = System.nanoTime();
        if (pos[0] != a.length) throw new IllegalStateException("trailing bytes in container: " + (a.length - pos[0]));
        Files.deleteIfExists(dummy);
        String out = "{\"jvm\":" + jvmInfo() + ",\"codec\":" + esc(codec) + ",\"cols\":" + types.length
                + ",\"stock_prefix_reader_identical\":" + prefixReaderIdentical + ",\"decode_s\":" + (t1 - t0) / 1e9 + "}";
        Files.write(Paths.get(result), out.getBytes(StandardCharsets.UTF_8));
    }

    static void timing(String manifest, String codecList, int warmup, int reps, String scratch, String result) throws Exception {
        String[] codecs = codecList.split(",");
        Path sd = Paths.get(scratch);
        Files.createDirectories(sd);
        Path dummyP = sd.resolve("_dummy_empty.bin");
        Files.write(dummyP, new byte[0]);
        String dummy = dummyP.toString();
        List<Col> cols = new ArrayList<>();
        for (String[] m : readManifest(manifest)) cols.add(loadCol(m, true, true));
        StringBuilder out = new StringBuilder("{\"jvm\":").append(jvmInfo()).append(",\"warmup\":").append(warmup)
                .append(",\"reps\":").append(reps).append(",\"codecs\":{");
        boolean firstK = true;
        for (String k : codecs) {
            if (!firstK) out.append(',');
            firstK = false;
            double[] cs = new double[reps], ds = new double[reps];
            long bytes = 0;
            boolean exact = true, exactF64 = true;  // record words (f32 fields narrowed) / f64 words
            String err = null;
            try {
                for (int r = 0; r < warmup + reps; r++) {
                    long tc = 0, td = 0;
                    long tot = 0;
                    for (Col c : cols) {
                        if (k.equals(ELF_OFFICIAL)) {
                            ByteArrayOutputStream bos = new ByteArrayOutputStream();
                            for (int s = 0; s < c.n; s += ELF_BLOCK) {
                                int e = Math.min(c.n, s + ELF_BLOCK);
                                long t0 = System.nanoTime();
                                byte[] b = c.type == 'f' ? elf32Block(c.v32, s, e) : elf64Block(c.v64, s, e);
                                tc += System.nanoTime() - t0;
                                putUvarint(bos, b.length);
                                bos.write(b);
                            }
                            byte[] stream = bos.toByteArray();
                            tot += stream.length;
                            int[] pos = {0};
                            float[] o32 = c.type == 'f' ? new float[c.n] : null;
                            double[] o64 = c.type == 'f' ? null : new double[c.n];
                            int kk = 0;
                            for (int s = 0; s < c.n; s += ELF_BLOCK) {
                                byte[] blk = take(stream, pos);
                                long t0 = System.nanoTime();
                                if (c.type == 'f') {
                                    List<Float> vals = new ElfDecompressor32(Arrays.copyOf(blk, Math.max(blk.length, ELF32_BUF))).decompress();
                                    td += System.nanoTime() - t0;
                                    for (Float f : vals) if (kk < c.n) o32[kk++] = f; else kk++;
                                } else {
                                    List<Double> vals = new ElfDecompressor(Arrays.copyOf(blk, Math.max(blk.length, ELF64_BUF))).decompress();
                                    td += System.nanoTime() - t0;
                                    for (Double d : vals) if (kk < c.n) o64[kk++] = d; else kk++;
                                }
                            }
                            exact &= kk == c.n && (c.type == 'f' ? sameBits(o32, c.v32) : sameBits(o64, c.v64));
                        } else {
                            String name = bundleName(k);
                            if (name == null) throw new IllegalArgumentException("unknown codec " + k);
                            Encoder enc = AlgorithmsManager.getEncoder("double", name, "<memory>");
                            MemStreamWriter w = new MemStreamWriter(c.n * 9 + 4096);
                            ENC_OUT.set(enc, w);
                            double[] v = c.v64;
                            long t0 = System.nanoTime();
                            for (int i = 0; i < c.n; i++) enc.encode(v[i]);
                            enc.close();
                            enc.flush();
                            long t1 = System.nanoTime();
                            tc += t1 - t0;
                            byte[] stream = w.toByteArray();
                            tot += stream.length;
                            Decoder dec = bundleMemDecoder(name, stream, dummy);
                            double[] o = new double[c.n];
                            long t2 = System.nanoTime();
                            for (int i = 0; i < c.n; i++) o[i] = dec.decodeDouble();
                            long t3 = System.nanoTime();
                            td += t3 - t2;
                            boolean e64 = sameBits(o, v);
                            exactF64 &= e64;
                            if (c.type == 'f' && !e64) {
                                float[] o32 = new float[c.n];
                                for (int i = 0; i < c.n; i++) o32[i] = (float) o[i];
                                exact &= sameBits(o32, c.v32);
                            } else exact &= e64;
                        }
                    }
                    if (r >= warmup) {
                        cs[r - warmup] = tc / 1e9;
                        ds[r - warmup] = td / 1e9;
                    }
                    bytes = tot;
                }
            } catch (Throwable t) {
                err = errString(t);
            }
            out.append(esc(k)).append(":{\"compress_s\":").append(Arrays.toString(cs)).append(",\"decompress_s\":")
                    .append(Arrays.toString(ds)).append(",\"stream_bytes\":").append(bytes).append(",\"exact\":")
                    .append(exact && err == null).append(",\"exact_f64\":").append(exactF64 && err == null)
                    .append(",\"error\":").append(esc(err)).append('}');
        }
        out.append("}}");
        Files.deleteIfExists(dummyP);
        Files.write(Paths.get(result), out.toString().getBytes(StandardCharsets.UTF_8));
    }

    static void selftest(String scratch) throws Exception {
        Path sd = Paths.get(scratch);
        Files.createDirectories(sd);
        Path tmp = sd.resolve("_selftest.bin");
        Path dummyP = sd.resolve("_dummy_empty.bin");
        Files.write(dummyP, new byte[0]);
        Random rnd = new Random(20261203L);
        Map<String, double[]> cases = new LinkedHashMap<>();
        int[] ns = {1, 7, 1023, 1025, 4097};
        for (int n : ns) {
            double[] dec2 = new double[n], raw = new double[n];
            for (int i = 0; i < n; i++) {
                dec2[i] = Math.round(rnd.nextGaussian() * 10000) / 100.0;
                raw[i] = Double.longBitsToDouble(rnd.nextLong());
            }
            cases.put("dec2_n" + n, dec2);
            cases.put("rawbits_n" + n, raw);
        }
        double[] special = {0.0, -0.0, 1.5, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.MIN_VALUE,
                -Double.MAX_VALUE, 1e-310, 3.14159, 3.14159, -0.0, 0.0, 100.25};
        cases.put("special", special);
        double[] f32w = new double[5000];
        for (int i = 0; i < f32w.length; i++) f32w[i] = (double) (float) (rnd.nextGaussian() * 50);
        cases.put("widened_f32", f32w);
        System.out.println("codec      case            n   bytes  writer_identical  stock_exact  mem_exact");
        for (int ci = 0; ci < BUNDLE_KEYS.length; ci++) {
            for (Map.Entry<String, double[]> e : cases.entrySet()) {
                double[] v = e.getValue();
                String res;
                try {
                    byte[] mem = bundleEncodeMem(BUNDLE_NAMES[ci], v);
                    byte[] stock = bundleEncodeStock(BUNDLE_NAMES[ci], v, tmp);
                    boolean ident = Arrays.equals(mem, stock);
                    boolean se = sameBits(bundleDecodeStock(BUNDLE_NAMES[ci], stock, v.length, tmp), v);
                    boolean me = sameBits(bundleDecodeMem(BUNDLE_NAMES[ci], stock, v.length, dummyP.toString()), v);
                    res = String.format("%7d  %-16s  %-11s  %s", stock.length, ident, se, me);
                } catch (Throwable t) {
                    res = "ERROR " + errString(t);
                }
                System.out.printf("%-10s %-14s %6d %s%n", BUNDLE_KEYS[ci], e.getKey(), v.length, res);
            }
        }
        for (Map.Entry<String, double[]> e : cases.entrySet()) {
            for (char type : new char[]{'d', 'f'}) {
                Col c = new Col();
                c.type = type;
                c.n = e.getValue().length;
                c.v64 = e.getValue();
                c.v32 = new float[c.n];
                for (int i = 0; i < c.n; i++) c.v32[i] = (float) c.v64[i];
                String res;
                try {
                    byte[] s = elfOfficialEncode(c);
                    Object o = elfOfficialDecode(s, type, c.n);
                    boolean ex = type == 'f' ? sameBits((float[]) o, c.v32) : sameBits((double[]) o, c.v64);
                    res = String.format("%7d  %-16s  %-11s  %s", s.length, "-", ex, "-");
                } catch (Throwable t) {
                    res = "ERROR " + errString(t);
                }
                System.out.printf("%-10s %-14s %6d %s%n", "elfoff_" + type, e.getKey(), c.n, res);
            }
        }
        Files.deleteIfExists(dummyP);
        System.out.println(jvmInfo());
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 0) throw new IllegalArgumentException("usage: encode|decode|timing|selftest ...");
        switch (args[0]) {
            case "encode":
                encode(args[1], args[2], args[3], Integer.parseInt(args[4]), args[5]);
                break;
            case "decode":
                decode(args[1], args[2], args[3], Integer.parseInt(args[4]), args[5], args[6]);
                break;
            case "timing":
                timing(args[1], args[2], Integer.parseInt(args[3]), Integer.parseInt(args[4]), args[5], args[6]);
                break;
            case "selftest":
                selftest(args[1]);
                break;
            default:
                throw new IllegalArgumentException("unknown command " + args[0]);
        }
    }
}
