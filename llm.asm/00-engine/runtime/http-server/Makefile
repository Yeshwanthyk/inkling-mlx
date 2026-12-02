NASM ?= nasm
LD ?= ld
BINARY := build/asm-llm-server

.PHONY: all test
all: $(BINARY)

build/server.o: server.asm $(wildcard *.inc)
	mkdir -p build
	$(NASM) -Werror -f elf64 -o $@ $<

$(BINARY): build/server.o
	$(LD) -nostdlib -static -z noexecstack -o $@ $<

# A separate build preserves the original ABI limits for existing backends.
build/asm-llm-server-long: server.asm $(wildcard *.inc)
	mkdir -p build
	$(NASM) -Werror -DBODY_MAX=2097152 -DABI_MAX_PROMPT=2162688 -DINFERENCE_TIMEOUT=1800 -DMAX_GEN=8192 -DRELEASE_ZERO_PAGES=1 -f elf64 -o build/server-long.o $<
	$(LD) -nostdlib -static -z noexecstack -o $@ build/server-long.o

test: all
	python3 test_server.py $(BINARY)
