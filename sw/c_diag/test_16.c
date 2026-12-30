#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <stdint.h>

/**
 * test_16.c - Low-level Bare-Metal C MMIO Diagnostic Utility
 * Probes /dev/uio4 physical registers with hardware memory barriers (dmb sy)
 * Used to isolate and debug the 128-bit SmartConnect bus trap on Xilinx Kria KV260.
 */
int main(int argc, char *argv[]) {
    printf("=================================================================\n");
    printf("  Kria KV260 Bare-Metal MMIO Diagnostic Prober (/dev/uio4)\n");
    printf("=================================================================\n");

    int fd = open("/dev/uio4", O_RDWR | O_SYNC);
    if (fd < 0) {
        perror("[-] Failed to open /dev/uio4");
        return 1;
    }

    volatile uint32_t *regs = (volatile uint32_t *)mmap(NULL, 0x1000, 
                                                        PROT_READ | PROT_WRITE, 
                                                        MAP_SHARED, fd, 0);
    if (regs == MAP_FAILED) {
        perror("[-] mmap failed");
        close(fd);
        return 1;
    }

    printf("[+] Memory-mapped 4KB register space at base address.\n");
    printf("[+] Executing 16 consecutive 32-bit writes with 'dmb sy' barriers...\n\n");

    for (int w = 0; w < 16; w++) {
        uint32_t val = 0xA0000000 | (w << 8) | w;
        regs[w] = val;
        
        // Full System Data Memory Barrier to enforce bus order
        asm volatile("dmb sy" ::: "memory");
        
        uint32_t addr = regs[791]; // Last captured write address
        uint32_t data = regs[792]; // Last captured write data
        uint32_t cnt  = regs[793]; // Write pulse counter
        uint32_t p0   = regs[788]; // Pixel 0 readback probe

        printf("  Word %2d (byte 0x%03X) wrote 0x%08X -> addr=0x%03X, data=0x%08X, cnt=%u, p0=0x%02X\n",
               w, w * 4, val, addr, data, cnt, p0);
    }

    printf("\n[+] MMIO register probe completed successfully.\n");
    munmap((void *)regs, 0x1000);
    close(fd);
    return 0;
}
