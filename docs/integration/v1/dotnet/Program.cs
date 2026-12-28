// Test-only B1 wire probe; no application, SQLite or decoder references.
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

static class Probe
{
    static string Root = "";
    static int Checks;
    static JsonNode Read(string p) => JsonNode.Parse(File.ReadAllBytes(Path.Combine(Root, p)))!;
    static string S(JsonNode n, string k) => n[k]!.GetValue<string>();
    static long N(JsonNode n, string k) => n[k]!.GetValue<long>();
    static string Hash(byte[] b) => Convert.ToHexString(SHA256.HashData(b)).ToLowerInvariant();
    static void Check(bool ok, string message) { Checks++; if (!ok) throw new InvalidDataException(message); }
    static byte[] Bytes(ZipArchiveEntry e)
    {
        using var input = e.Open(); using var output = new MemoryStream();
        input.CopyTo(output); return output.ToArray();
    }
    static JsonNode Head(string name)
    {
        using var zip = ZipFile.OpenRead(Path.Combine(Root, "corpus/packages", name + ".zip"));
        var raw = Bytes(zip.GetEntry("manifest.json")!);
        var m = JsonNode.Parse(raw)!;
        Check(S(m, "format") == "sorta-geostack-exchange" && N(m["version"]!, "major") == 1, "format/version");
        foreach (var key in new[] { "collection_id", "snapshot_id" })
            Check(Guid.Parse(S(m, key)).ToString("D") == S(m, key), key);
        foreach (var i in m["inventory"]!.AsArray())
        {
            var bytes = Bytes(zip.GetEntry(S(i!, "path"))!);
            Check(bytes.Length == N(i!, "bytes") && Hash(bytes) == S(i!, "sha256"), "inventory");
        }
        var text = new UTF8Encoding(false, true).GetString(Bytes(zip.GetEntry("media.jsonl")!));
        var records = text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(s => JsonNode.Parse(s)!).ToArray();
        Check(records.LongLength == N(m, "record_count"), "count");
        var ids = records.Select(r => S(r, "record_id")).ToArray();
        Check(ids.Distinct(StringComparer.Ordinal).Count() == ids.Length, "record identity");
        foreach (var r in records)
        {
            Check(new[] { "photo", "raw", "video" }.Contains(S(r, "kind")), "kind");
            Check(!string.IsNullOrEmpty(S(r, "display_name")), "display name");
            if (r["original_gps"] is { } gps)
            {
                double lat = gps["point"]!["latitude"]!.GetValue<double>();
                double lon = gps["point"]!["longitude"]!.GetValue<double>();
                Check(double.IsFinite(lat) && lat >= -90 && lat <= 90 && double.IsFinite(lon) && lon >= -180 && lon <= 180, "GPS");
            }
            if (r["original"]!["content"] is { } content)
                Check(S(content, "sha256").Length == 64 && N(content, "bytes") >= 0, "original identity");
            if (name == "native-blake3")
                Check(S(r["original"]!["native_digest"]!, "algorithm") == "blake3"
                    && S(r["original"]!["native_digest"]!, "value") != S(r["original"]!["content"]!, "sha256"), "native is not SHA-256");
            if (r["preview"] is { } preview)
                Check(Hash(Bytes(zip.GetEntry(S(preview["locator"]!, "path"))!)) == S(preview, "sha256"), "preview identity");
        }
        return new JsonObject { ["collection_id"] = S(m, "collection_id"), ["snapshot_id"] = S(m, "snapshot_id"),
            ["revision"] = N(m, "revision"), ["content_id"] = Hash(raw),
            ["members"] = new JsonArray(ids.Select(s => (JsonNode?)JsonValue.Create(s)).ToArray()) };
    }
    static string Decision(JsonArray initial, JsonNode incoming, JsonArray? seen)
    {
        foreach (var old in initial.Concat(seen ?? new JsonArray()))
            if (S(old!, "snapshot_id") == S(incoming, "snapshot_id") &&
                new[] { "collection_id", "revision", "content_id" }.Any(k => !JsonNode.DeepEquals(old![k], incoming[k])))
                return "REJECT_SNAPSHOT_CONFLICT";
        var head = initial.FirstOrDefault(h => S(h!, "collection_id") == S(incoming, "collection_id"));
        if (head == null) return "ACCEPT_NEW";
        if (N(incoming, "revision") < N(head, "revision")) return "REJECT_OLDER";
        if (S(head, "snapshot_id") == S(incoming, "snapshot_id")) return "NOOP";
        if (N(head, "revision") == N(incoming, "revision")) return "REJECT_REVISION_CONFLICT";
        return "ACCEPT_REPLACE";
    }
    static string Selection(JsonNode c)
    {
        var selected = c["selected"]!.AsArray();
        var ids = selected.Select(r => S(r!, "row_id")).ToArray();
        if (ids.Length == 0 || ids.Distinct(StringComparer.Ordinal).Count() != ids.Length) return "REFUSE_SELECTION";
        if (!c["coherent_read"]!.GetValue<bool>()) return "REFUSE_READ_SNAPSHOT";
        var rows = c["current"]!.AsArray().ToDictionary(r => S(r!, "row_id"), r => r!, StringComparer.Ordinal);
        if (selected.Any(r => !rows.TryGetValue(S(r!, "row_id"), out var row) || !JsonNode.DeepEquals(r!["token"], row["token"]))) return "REFUSE_STALE";
        if (ids.Any(id => !rows[id]["eligible"]!.GetValue<bool>())) return "REFUSE_FORBIDDEN";
        return "READY";
    }
    public static int Main(string[] args)
    {
        Root = Path.GetFullPath(args.Single());
        foreach (var (path, digest) in Read("SHA256SUMS.json")["files"]!.AsObject())
            Check(Hash(File.ReadAllBytes(Path.Combine(Root, path))) == digest!.GetValue<string>(), "bundle " + path);
        var heads = Read("corpus/heads.json");
        int packages = 0;
        foreach (var c in Read("corpus/package-cases.json").AsArray())
            if (S(c!, "expected") == "VALID")
            {
                var name = Path.GetFileNameWithoutExtension(S(c!, "package"));
                Check(JsonNode.DeepEquals(Head(name), heads[name]), "head interpretation " + name);
                packages++;
            }
        var updates = Read("corpus/update-cases.json").AsArray();
        foreach (var c in updates)
            Check(Decision(c!["initial"]!.AsArray(), heads[S(c, "incoming")]!, c["seen_snapshots"] as JsonArray) == S(c, "expected"), "update " + S(c, "name"));
        var selections = Read("corpus/selection-cases.json").AsArray();
        foreach (var c in selections)
        {
            var result = Selection(c!);
            Check(result == S(c!, "expected"), "selection " + S(c!, "name"));
            IEnumerable<string> rows = result == "READY" ? c!["selected"]!.AsArray().Select(r => S(r!, "row_id")) : Array.Empty<string>();
            Check(rows.SequenceEqual(c!["expected_rows"]!.AsArray().Select(x => x!.GetValue<string>())), "selection membership");
        }
        var v = Read("corpus/interpretation.json");
        Check(N(v, "max_integer") == 9007199254740991L, "safe integer");
        Check(v["unknown"] == null && v["unknown_capture"]!["utc_offset_minutes"] == null, "unknown is null");
        Check(Guid.Parse(S(v, "uuid")).ToString("D") == S(v, "uuid"), "UUID roundtrip");
        Check(v["ordinal_ids"]!.AsArray().Select(x => x!.GetValue<string>()).Distinct(StringComparer.Ordinal).Count() == 2, "ordinal IDs");
        Check(Hash(File.ReadAllBytes(Path.Combine(Root, "corpus/originals/synthetic.png"))) == S(v, "original_sha256"), "original SHA");
        Check(S(v["windows_locator"]!, "type") == "windows_path" && S(v["android_locator"]!, "type") == "android_content_uri"
            && S(v["preview_locator"]!, "type") == "package_preview", "typed locators");
        Console.WriteLine($"PASS: .NET {packages} valid-package interpretations, {updates.Count} update decisions, {selections.Count} selection preconditions, {Checks} assertions. Schema-negative cases run in Python; no runtime atomicity claim.");
        return 0;
    }
}
