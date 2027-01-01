param(
    [Parameter(Mandatory=$true)][string]$Path,
    [Parameter(Mandatory=$true)][string]$Version,
    [Parameter(Mandatory=$true)][string]$Description,
    [Parameter(Mandatory=$true)][string]$OriginalFilename
)
$ErrorActionPreference = 'Stop'
$file = Get-Item -LiteralPath $Path
if ($Version -notmatch '^\d+\.\d+\.\d+(\.\d+)?$') { throw 'Windows file version must have three or four numeric components.' }
if ($OriginalFilename -notmatch '^idletoken-[a-z-]+\.exe$') { throw 'Unexpected IdleToken executable name.' }
$localEngine = $OriginalFilename -ceq 'idletoken-inference.exe' -and $Description -ceq 'Local Inference Engine'
if ((-not $localEngine -and $Description -notmatch '^IdleToken(?: |$)') -or $Description -match '(?i)llama|ggml') {
    throw 'Windows file descriptions must use IdleToken product names without backend branding.'
}
$v = $file.VersionInfo
$current = ($v.ProductName -eq 'IdleToken' -and $v.CompanyName -eq 'IdleToken' -and
    $v.FileDescription -eq $Description -and $v.FileVersion -eq $Version -and
    $v.ProductVersion -eq $Version -and $v.OriginalFilename -eq $OriginalFilename)
if ($current -and -not $localEngine) {
    Write-Output "WINDOWS_IDENTITY_OK: $OriginalFilename (already current)"
    exit 0
}
if ((Get-AuthenticodeSignature -LiteralPath $file.FullName).Status -ne 'NotSigned') {
    throw 'Resource changes must precede signing. Restage the unsigned build output.'
}
if (-not ('IdleTokenVersionResource' -as [type])) {
Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Text;
using System.ComponentModel;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using ResourceKey = System.Tuple<int, object, ushort>;
public static class IdleTokenVersionResource {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr BeginUpdateResource(string file, bool deleteExisting);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool UpdateResource(IntPtr update, IntPtr type, IntPtr name, ushort language, byte[] data, uint size);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool EndUpdateResource(IntPtr update, bool discard);
    const int Icon = 3, GroupIcon = 14;
    delegate bool NameCallback(IntPtr module, IntPtr type, IntPtr name, IntPtr param);
    delegate bool LanguageCallback(IntPtr module, IntPtr type, IntPtr name, ushort language, IntPtr param);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr LoadLibraryEx(string file, IntPtr handle, uint flags);
    [DllImport("kernel32.dll")]
    static extern bool FreeLibrary(IntPtr module);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool EnumResourceNames(IntPtr module, IntPtr type, NameCallback callback, IntPtr param);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool EnumResourceLanguages(IntPtr module, IntPtr type, IntPtr name, LanguageCallback callback, IntPtr param);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr FindResourceEx(IntPtr module, IntPtr type, IntPtr name, ushort language);
    [DllImport("kernel32.dll")]
    static extern uint SizeofResource(IntPtr module, IntPtr resource);
    [DllImport("kernel32.dll")]
    static extern IntPtr LoadResource(IntPtr module, IntPtr resource);
    [DllImport("kernel32.dll")]
    static extern IntPtr LockResource(IntPtr resource);

    // Read the unsigned staging copy as data. Include named groups and every
    // language so Windows cannot select a leftover icon by locale or size.
    static Dictionary<ResourceKey, byte[]> ReadIcons(string file) {
        var resources = new Dictionary<ResourceKey, byte[]>();
        IntPtr dll = LoadLibraryEx(file, IntPtr.Zero, 0x22); // DATAFILE | IMAGE_RESOURCE
        if (dll == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
        try {
            LanguageCallback read = delegate(IntPtr m, IntPtr type, IntPtr name, ushort lang, IntPtr unused) {
                IntPtr item = FindResourceEx(m, type, name, lang);
                if (item == IntPtr.Zero) return false;
                uint size = SizeofResource(m, item);
                IntPtr data = LockResource(LoadResource(m, item));
                if (data == IntPtr.Zero || size == 0 || size > 16777216) return false;
                byte[] bytes = new byte[size];
                Marshal.Copy(data, bytes, 0, bytes.Length);
                object id = (ulong)name.ToInt64() <= 65535 ? (object)name.ToInt32() : Marshal.PtrToStringUni(name);
                resources.Add(new ResourceKey(type.ToInt32(), id, lang), bytes);
                return true;
            };
            NameCallback languages = delegate(IntPtr m, IntPtr type, IntPtr name, IntPtr unused) {
                return EnumResourceLanguages(m, type, name, read, IntPtr.Zero);
            };
            foreach (int type in new int[] { Icon, GroupIcon }) {
                if (!EnumResourceNames(dll, (IntPtr)type, languages, IntPtr.Zero)) {
                    int error = Marshal.GetLastWin32Error();
                    if (error != 1813 && error != 1812) throw new Win32Exception(error);
                }
            }
        } finally { FreeLibrary(dll); }
        return resources;
    }

    // ICO directory entries contain a file offset. A Windows group instead
    // points at the corresponding RT_ICON by a 16-bit resource ID.
    static Dictionary<ResourceKey, byte[]> AppIcons(string path) {
        var images = new Dictionary<ResourceKey, byte[]>();
        byte[] ico = File.ReadAllBytes(path);
        if (ico.Length < 6 || BitConverter.ToUInt32(ico, 0) != 0x00010000)
            throw new InvalidDataException("Invalid application ICO header");
        int count = BitConverter.ToUInt16(ico, 4), start = 6 + 16 * count;
        if (count == 0 || count > 256 || start > ico.Length)
            throw new InvalidDataException("Invalid application ICO directory");
        using (var group = new MemoryStream()) using (var writer = new BinaryWriter(group)) {
            writer.Write(ico, 0, 6);
            for (int i = 0; i < count; ++i) {
                int entry = 6 + i * 16;
                int size = BitConverter.ToInt32(ico, entry + 8), offset = BitConverter.ToInt32(ico, entry + 12);
                if (size <= 0 || offset < start || offset > ico.Length - size)
                    throw new InvalidDataException("Invalid application ICO image");
                byte[] image = new byte[size];
                Buffer.BlockCopy(ico, offset, image, 0, size);
                images.Add(new ResourceKey(Icon, i + 1, 0x0409), image);
                writer.Write(ico, entry, 12);
                writer.Write((ushort)(i + 1));
            }
            images.Add(new ResourceKey(GroupIcon, 1, 0x0409), group.ToArray());
        }
        return images;
    }

    static void Write(IntPtr update, ResourceKey key, byte[] bytes) {
        string named = key.Item2 as string;
        IntPtr id = named == null ? (IntPtr)(int)key.Item2 : Marshal.StringToHGlobalUni(named);
        try {
            if (!UpdateResource(update, (IntPtr)key.Item1, id, key.Item3, bytes,
                                bytes == null ? 0u : (uint)bytes.Length))
                throw new Win32Exception(Marshal.GetLastWin32Error());
        } finally { if (named != null) Marshal.FreeHGlobal(id); }
    }
    static void Align(BinaryWriter writer) { while ((writer.BaseStream.Position & 3) != 0) writer.Write((byte)0); }
    static byte[] Node(string key, ushort type, byte[] value, ushort valueLength, params byte[][] children) {
        using (var stream = new MemoryStream()) using (var writer = new BinaryWriter(stream)) {
            writer.Write((ushort)0); writer.Write(valueLength); writer.Write(type);
            writer.Write(Encoding.Unicode.GetBytes(key + "\0")); Align(writer);
            writer.Write(value);
            foreach (var child in children) { Align(writer); writer.Write(child); }
            long length = stream.Length;
            if (length > ushort.MaxValue) throw new InvalidOperationException("Version resource is too large");
            stream.Position = 0; writer.Write((ushort)length);
            return stream.ToArray();
        }
    }
    static byte[] Text(string key, string value) {
        return Node(key, 1, Encoding.Unicode.GetBytes(value + "\0"), checked((ushort)(value.Length + 1)));
    }
    public static void Stamp(string file, string version, string description, string original,
                             string copyright, string iconPath, bool current) {
        var icons = String.IsNullOrEmpty(iconPath) ? null : AppIcons(iconPath);
        var previous = icons == null ? null : ReadIcons(file);
        Func<Dictionary<ResourceKey, byte[]>, bool> matches = actual =>
            actual.Count == icons.Count && icons.All(x =>
                actual.ContainsKey(x.Key) && actual[x.Key].SequenceEqual(x.Value));
        if (current && (icons == null || matches(previous))) return;
        string[] parts = version.Split('.'); ushort[] numbers = new ushort[4];
        for (int i = 0; i < parts.Length; ++i) numbers[i] = ushort.Parse(parts[i]);
        uint ms = ((uint)numbers[0] << 16) | numbers[1], ls = ((uint)numbers[2] << 16) | numbers[3];
        byte[] fixedInfo;
        using (var stream = new MemoryStream()) using (var writer = new BinaryWriter(stream)) {
            foreach (uint value in new uint[] {0xFEEF04BD, 0x00010000, ms, ls, ms, ls, 0x3F, 0, 0x00040004, 1, 0, 0, 0}) writer.Write(value);
            fixedInfo = stream.ToArray();
        }
        byte[] empty = new byte[0];
        byte[] strings = Node("StringFileInfo", 1, empty, 0,
            Node("040904b0", 1, empty, 0,
                Text("CompanyName", "IdleToken"), Text("ProductName", "IdleToken"),
                Text("FileDescription", description), Text("FileVersion", version),
                Text("ProductVersion", version), Text("OriginalFilename", original),
                Text("InternalName", System.IO.Path.GetFileNameWithoutExtension(original)),
                Text("LegalCopyright", copyright)));
        byte[] translations = Node("VarFileInfo", 1, empty, 0,
            Node("Translation", 0, new byte[] {0x09, 0x04, 0xb0, 0x04}, 4));
        byte[] resource = Node("VS_VERSION_INFO", 0, fixedInfo, 52, strings, translations);
        IntPtr update = BeginUpdateResource(file, false);
        if (update == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
        try {
            Write(update, new ResourceKey(16, 1, 0x0409), resource);
            if (icons != null) {
                foreach (var key in previous.Keys)
                    if (!icons.ContainsKey(key)) Write(update, key, null);
                foreach (var pair in icons) Write(update, pair.Key, pair.Value);
            }
        } catch { EndUpdateResource(update, true); throw; }
        if (!EndUpdateResource(update, false)) throw new Win32Exception(Marshal.GetLastWin32Error());
        if (icons != null && !matches(ReadIcons(file)))
            throw new InvalidDataException("Windows engine icon verification failed");
    }
}
'@
}
$copyright = 'Copyright IdleToken contributors. See bundled licenses.'
$iconPath = ''
if ($localEngine) {
    $copyright = if ($v.LegalCopyright) { $v.LegalCopyright } else { 'See bundled licenses.' }
    $iconPath = (Get-Item -LiteralPath "$PSScriptRoot\..\client\src-tauri\icons\icon.ico").FullName
}
[IdleTokenVersionResource]::Stamp($file.FullName, $Version, $Description, $OriginalFilename, $copyright, $iconPath, $current)
$actual = [Diagnostics.FileVersionInfo]::GetVersionInfo($file.FullName)
if ($actual.ProductName -ne 'IdleToken' -or $actual.FileDescription -ne $Description -or
    $actual.FileVersion -ne $Version -or $actual.OriginalFilename -ne $OriginalFilename) {
    throw 'The written Windows version resource failed verification.'
}
Write-Output "WINDOWS_IDENTITY_OK: $OriginalFilename"
