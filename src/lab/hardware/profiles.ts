import type { ProvenanceKind, StorageDtype } from '../core/types.ts'

export interface HardwareProfile {
  readonly id: string
  readonly name: string
  readonly vendor: string
  readonly provenance: ProvenanceKind
  readonly assumptions: string
  readonly vramGB: number
  readonly hostRamGB: number
  readonly memoryBandwidthGBs: number
  readonly pcieLabel: string
  readonly pcieBandwidthGBs: number
  readonly pcieStartupLatencyUs: number
  readonly warpSize: number
  readonly smCount: number
  readonly sharedMemPerSmKB: number
  readonly registersPerSm: number
  readonly peakTflops: Readonly<Record<StorageDtype, number>>
}

export const HARDWARE_PROFILES: readonly HardwareProfile[] = Object.freeze([
  {
    id: 'rtx4090',
    name: 'NVIDIA RTX 4090 (Simulated)',
    vendor: 'NVIDIA Ada Lovelace',
    provenance: 'simulated-policy',
    assumptions: '24 GB GDDR6X @ 1008 GB/s, PCIe 4.0 x16 (~24 GB/s effective, 18 µs startup), 128 SMs.',
    vramGB: 24,
    hostRamGB: 64,
    memoryBandwidthGBs: 1008,
    pcieLabel: 'PCIe 4.0 x16',
    pcieBandwidthGBs: 24,
    pcieStartupLatencyUs: 18,
    warpSize: 32,
    smCount: 128,
    sharedMemPerSmKB: 100,
    registersPerSm: 65536,
    peakTflops: { fp32: 82.6, bf16: 165.2, fp16: 165.2, int8: 330.3, int4: 660.6 },
  },
  {
    id: 'h100_sxm5',
    name: 'NVIDIA H100 SXM5 (Simulated)',
    vendor: 'NVIDIA Hopper',
    provenance: 'simulated-policy',
    assumptions: '80 GB HBM3 @ 3350 GB/s, PCIe 5.0 x16 host link (~52 GB/s effective, 12 µs startup), 132 SMs.',
    vramGB: 80,
    hostRamGB: 256,
    memoryBandwidthGBs: 3350,
    pcieLabel: 'PCIe 5.0 x16',
    pcieBandwidthGBs: 52,
    pcieStartupLatencyUs: 12,
    warpSize: 32,
    smCount: 132,
    sharedMemPerSmKB: 228,
    registersPerSm: 65536,
    peakTflops: { fp32: 67.0, bf16: 989.0, fp16: 989.0, int8: 1979.0, int4: 1979.0 },
  },
  {
    id: 'm3_max',
    name: 'Apple M3 Max Unified (Simulated)',
    vendor: 'Apple Silicon',
    provenance: 'simulated-policy',
    assumptions: '64 GB Unified LPDDR5 @ 400 GB/s, zero-copy unified memory (2 µs paging latency, 300 GB/s copy).',
    vramGB: 48,
    hostRamGB: 64,
    memoryBandwidthGBs: 400,
    pcieLabel: 'Unified Fabric',
    pcieBandwidthGBs: 300,
    pcieStartupLatencyUs: 2,
    warpSize: 32,
    smCount: 40,
    sharedMemPerSmKB: 32,
    registersPerSm: 32768,
    peakTflops: { fp32: 14.2, bf16: 28.4, fp16: 28.4, int8: 56.8, int4: 56.8 },
  },
  {
    id: 'ref_cpu',
    name: 'Reference Desktop CPU (Simulated)',
    vendor: 'x86-64 AVX-512 / DDR5',
    provenance: 'simulated-policy',
    assumptions: '64 GB DDR5 @ 85 GB/s, L3-to-DRAM staging (1 µs startup, 85 GB/s), 16 cores.',
    vramGB: 64,
    hostRamGB: 64,
    memoryBandwidthGBs: 85,
    pcieLabel: 'DDR5 Bus',
    pcieBandwidthGBs: 85,
    pcieStartupLatencyUs: 1,
    warpSize: 16,
    smCount: 16,
    sharedMemPerSmKB: 48,
    registersPerSm: 16384,
    peakTflops: { fp32: 1.8, bf16: 3.6, fp16: 3.6, int8: 7.2, int4: 7.2 },
  },
])

export function getHardwareProfile(id: string): HardwareProfile {
  return HARDWARE_PROFILES.find((p) => p.id === id) ?? HARDWARE_PROFILES[0]!
}

export function dtypeByteSize(dtype: StorageDtype): number {
  switch (dtype) {
    case 'fp32': return 4
    case 'bf16':
    case 'fp16': return 2
    case 'int8': return 1
    case 'int4': return 0.5
  }
}
