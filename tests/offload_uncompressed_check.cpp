/* offload_uncompressed_check -- every built binary's GPU code is an uncompressed offload bundle.
 *
 *   offload_uncompressed_check DIR...
 *
 * The engine extracts code objects from clang offload bundles itself and refuses a compressed one
 * ("CCOB") at the kernel's first launch (core/device/aql_code.cpp). Some ROCm toolchains compress
 * by default, so every target with HIP sources passes --no-offload-compress
 * (rad_hip_uncompressed, cmake/RadAddPlugin.cmake); this checks the result on the files the build
 * wrote, so a target that misses the flag fails here instead of at first launch.
 *
 * Only the .hip_fatbin section is read: the loader's own "CCOB" literal lives in .rodata. Files
 * that are not ELF, or have no such section, are passed over. Exit 0 when every section is
 * uncompressed, 1 naming each file that is not, 77 (ctest's skip) when no file had a section.
 */
#include <elf.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

/* Reads n bytes at off; false past the end. */
bool read_at(std::ifstream& in, uint64_t off, void* dst, size_t n) {
    in.clear();
    in.seekg((std::streamoff)off);
    return (bool)in.read(static_cast<char*>(dst), (std::streamsize)n);
}

/* The .hip_fatbin section of an ELF64 file, or false. Reads the headers and that section only:
 * the tools are hundreds of MB each. */
bool fatbin_section(std::ifstream& in, std::string* out) {
    Elf64_Ehdr eh;
    if (!read_at(in, 0, &eh, sizeof eh) || std::memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
        eh.e_ident[EI_CLASS] != ELFCLASS64 || eh.e_shoff == 0 || eh.e_shentsize != sizeof(Elf64_Shdr) ||
        eh.e_shstrndx >= eh.e_shnum)
        return false;
    std::vector<Elf64_Shdr> sh(eh.e_shnum);
    if (!read_at(in, eh.e_shoff, sh.data(), sh.size() * sizeof(Elf64_Shdr))) return false;
    std::string names(sh[eh.e_shstrndx].sh_size, '\0');
    if (!read_at(in, sh[eh.e_shstrndx].sh_offset, names.data(), names.size())) return false;
    for (const Elf64_Shdr& s : sh) {
        if (s.sh_type == SHT_NOBITS || s.sh_name >= names.size()) continue;
        if (std::strcmp(names.c_str() + s.sh_name, ".hip_fatbin") != 0) continue;
        out->assign(s.sh_size, '\0');
        return read_at(in, s.sh_offset, out->data(), out->size());
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: offload_uncompressed_check DIR...\n");
        return 2;
    }
    int checked = 0, bad = 0;
    for (int a = 1; a < argc; ++a) {
        std::error_code ec;
        for (fs::recursive_directory_iterator it(argv[a], ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            std::ifstream in(it->path(), std::ios::binary);
            std::string sec;
            if (!in || !fatbin_section(in, &sec) || sec.empty()) continue;
            ++checked;
            if (sec.find("CCOB") != std::string::npos) {
                std::printf("  FAIL %s: its .hip_fatbin holds a compressed offload bundle (CCOB); "
                            "build its HIP sources with --no-offload-compress (rad_hip_uncompressed)\n",
                            it->path().c_str());
                ++bad;
            }
        }
        if (ec) {
            std::printf("  FAIL cannot read %s: %s\n", argv[a], ec.message().c_str());
            ++bad;
        }
    }
    std::printf("%d file(s) with GPU code checked, %d compressed\n", checked, bad);
    if (bad) return 1;
    return checked ? 0 : 77;
}
