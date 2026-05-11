#!/usr/bin/env python3
"""
HASH256 GPU Miner CLI
Single-wallet miner with optional multi-GPU coordinator mode.
"""

import os
import sys
import time
import ctypes
import argparse
import signal
import json
import random
import subprocess
import multiprocessing as mp
from pathlib import Path

try:
    from web3 import Web3
    from eth_account import Account
except ImportError:
    print("ERROR: pip install web3 eth-account")
    sys.exit(1)

# Load .env if present
env_file = Path(__file__).parent / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

HASH_CONTRACT = "0xAC7b5d06fa1e77D08aea40d46cB7C5923A87A0cc"
CHAIN_ID = 1

CONTRACT_ABI = json.loads("""[
    {"inputs":[{"internalType":"address","name":"miner","type":"address"}],"name":"getChallenge","outputs":[{"internalType":"bytes32","name":"","type":"bytes32"}],"stateMutability":"view","type":"function"},
    {"inputs":[],"name":"currentDifficulty","outputs":[{"internalType":"uint256","name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
    {"inputs":[{"internalType":"uint256","name":"nonce","type":"uint256"}],"name":"mine","outputs":[],"stateMutability":"nonpayable","type":"function"},
    {"inputs":[],"name":"miningState","outputs":[{"internalType":"uint256","name":"era","type":"uint256"},{"internalType":"uint256","name":"reward","type":"uint256"},{"internalType":"uint256","name":"difficulty","type":"uint256"},{"internalType":"uint256","name":"minted","type":"uint256"},{"internalType":"uint256","name":"remaining","type":"uint256"},{"internalType":"uint256","name":"epoch","type":"uint256"},{"internalType":"uint256","name":"epochBlocksLeft_","type":"uint256"}],"stateMutability":"view","type":"function"},
    {"inputs":[],"name":"currentReward","outputs":[{"internalType":"uint256","name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
    {"inputs":[],"name":"totalMints","outputs":[{"internalType":"uint256","name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
    {"inputs":[],"name":"totalMiningMinted","outputs":[{"internalType":"uint256","name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
    {"inputs":[],"name":"totalSupply","outputs":[{"internalType":"uint256","name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
    {"inputs":[],"name":"epochBlocksLeft","outputs":[{"internalType":"uint256","name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
    {"inputs":[],"name":"genesisComplete","outputs":[{"internalType":"bool","name":"","type":"bool"}],"stateMutability":"view","type":"function"}
]""")


class GPUMiner:
    def __init__(self, lib_path=None):
        if lib_path is None:
            script_dir = Path(__file__).parent
            candidates = [
                script_dir / "cuda" / "libhash256miner.so",
                script_dir / "cuda" / "libhash256miner.dylib",
            ]
            for c in candidates:
                if c.exists():
                    lib_path = str(c)
                    break
        if lib_path is None or not Path(lib_path).exists():
            raise FileNotFoundError("CUDA library not found. Build: cd cuda && make ARCH=sm_89")
        self.lib = ctypes.CDLL(lib_path)
        self.lib.mine_batch.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_char_p,
        ]
        self.lib.mine_batch.restype = ctypes.c_int
        self.lib.get_gpu_info.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.get_gpu_info.restype = ctypes.c_int

    def info(self):
        info_buf = ctypes.create_string_buffer(512)
        count = self.lib.get_gpu_info(info_buf, 512)
        return count, info_buf.value.decode()

    def mine(self, challenge_hex, target_hex, start_nonce, batch_size=16777216, threads_per_block=256):
        challenge_hex = challenge_hex.replace("0x", "").lower()
        target_hex = target_hex.replace("0x", "").lower()
        nonce_out = ctypes.create_string_buffer(65)
        hash_out = ctypes.create_string_buffer(65)
        found = self.lib.mine_batch(
            challenge_hex.encode(), target_hex.encode(),
            ctypes.c_uint64(start_nonce), ctypes.c_uint64(batch_size),
            ctypes.c_int(threads_per_block), nonce_out, hash_out,
        )
        if found:
            return nonce_out.value.decode(), hash_out.value.decode()
        return None, None


class CPUMiner:
    def __init__(self):
        print("  [CPU] CPU fallback mode (SLOW - for testing only)")

    def mine(self, challenge_hex, target_hex, start_nonce, batch_size=50000, threads_per_block=0):
        challenge_bytes = bytes.fromhex(challenge_hex.replace("0x", ""))
        target_int = int(target_hex.replace("0x", ""), 16)
        for i in range(batch_size):
            nonce = start_nonce + i
            nonce_bytes = nonce.to_bytes(32, byteorder='big')
            hash_result = Web3.keccak(challenge_bytes + nonce_bytes)
            if int.from_bytes(hash_result, 'big') < target_int:
                return nonce_bytes.hex(), hash_result.hex()
        return None, None


class HashContract:
    def __init__(self, rpc_url, private_key):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))
        if not self.w3.is_connected():
            raise ConnectionError(f"Cannot connect to RPC: {rpc_url}")
        self.contract = self.w3.eth.contract(address=Web3.to_checksum_address(HASH_CONTRACT), abi=CONTRACT_ABI)
        self.private_key = private_key
        self.account = Account.from_key(private_key)
        self.wallet = self.account.address
        print(f"  [RPC] Connected | Chain: {self.w3.eth.chain_id} | Block: {self.w3.eth.block_number}")
        print(f"  [WALLET] {self.wallet}")

    def get_challenge(self):
        return self.contract.functions.getChallenge(self.wallet).call().hex()

    def get_difficulty(self):
        return self.contract.functions.currentDifficulty().call()

    def difficulty_to_target_hex(self, difficulty):
        return difficulty.to_bytes(32, byteorder='big').hex()

    def get_mining_state(self):
        try:
            r = self.contract.functions.miningState().call()
            return {"era": r[0], "reward": r[1], "difficulty": r[2], "minted": r[3], "remaining": r[4], "epoch": r[5], "epochBlocksLeft": r[6]}
        except Exception:
            diff = self.contract.functions.currentDifficulty().call()
            return {"era": 0, "reward": 0, "difficulty": diff, "minted": 0, "remaining": 0, "epoch": 0, "epochBlocksLeft": 0}

    def submit_solution(self, nonce_int, expected_challenge=None, gas_price_gwei=None, gas_limit=300000, priority_fee_gwei=5.0):
        current_challenge = self.get_challenge()
        if expected_challenge and current_challenge != expected_challenge:
            raise RuntimeError("challenge changed before submit; stale solution dropped")

        gas_limit_final = gas_limit
        try:
            est = self.contract.functions.mine(nonce_int).estimate_gas({'from': self.wallet})
            gas_limit_final = int(max(200000, min(450000, int(est * 1.5))))
        except Exception:
            pass

        tx_base = {
            'from': self.wallet,
            'nonce': self.w3.eth.get_transaction_count(self.wallet),
            'gas': gas_limit_final,
            'chainId': CHAIN_ID,
        }

        block = None
        try:
            block = self.w3.eth.get_block('latest')
        except Exception:
            block = None

        if gas_price_gwei is not None:
            tx_base['gasPrice'] = self.w3.to_wei(gas_price_gwei, 'gwei')
        elif block and block.get('baseFeePerGas') is not None:
            priority = self.w3.to_wei(priority_fee_gwei, 'gwei')
            base_fee = int(block['baseFeePerGas'])
            tx_base['maxPriorityFeePerGas'] = priority
            tx_base['maxFeePerGas'] = base_fee * 3 + priority
        else:
            tx_base['gasPrice'] = max(self.w3.eth.gas_price, self.w3.to_wei(priority_fee_gwei, 'gwei'))

        tx = self.contract.functions.mine(nonce_int).build_transaction(tx_base)
        signed = self.w3.eth.account.sign_transaction(tx, self.private_key)
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        print(f"  [TX] Sent: {tx_hash.hex()}")
        print(f"  [TX] https://etherscan.io/tx/{tx_hash.hex()}")
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)
        if receipt['status'] == 1:
            print(f"  [TX] CONFIRMED! Block: {receipt['blockNumber']} | Gas: {receipt['gasUsed']}")
            return True
        print("  [TX] FAILED!")
        return False

    def display_info(self):
        try:
            state = self.get_mining_state()
            genesis = self.contract.functions.genesisComplete().call()
            reward_hash = float(Web3.from_wei(state["reward"], 'ether')) if state["reward"] > 0 else 0
            print(f"\n  {'='*55}")
            print("  HASH Token - Mining Info")
            print(f"  {'='*55}")
            print(f"  Contract:      {HASH_CONTRACT}")
            print(f"  Genesis:       {'Complete' if genesis else 'NOT COMPLETE (mining not active!)'}")
            print(f"  Era:           {state['era']}")
            print(f"  Reward:        {reward_hash:.4f} HASH/mint")
            print(f"  Difficulty:    {state['difficulty']}")
            print(f"  Total Minted:  {state['minted']}")
            print(f"  Remaining:     {state['remaining']}")
            print(f"  Epoch:         {state['epoch']}")
            print(f"  Epoch Blocks Left: {state['epochBlocksLeft']}")
            print(f"  {'='*55}\n")
            return genesis
        except Exception as e:
            print(f"  [WARN] Could not fetch contract info: {e}")
            return True


def detect_gpu_count():
    try:
        out = subprocess.check_output(['nvidia-smi', '-L'], text=True)
        return sum(1 for line in out.splitlines() if line.strip().startswith('GPU '))
    except Exception:
        try:
            miner = GPUMiner()
            count, _ = miner.info()
            return max(1, count)
        except Exception:
            return 1


def worker_loop(gpu_id, lib_path, job_q, res_q):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    miner = GPUMiner(lib_path=lib_path)
    _, info = miner.info()
    res_q.put({'type': 'hello', 'gpu_id': gpu_id, 'info': info})
    while True:
        job = job_q.get()
        if job is None:
            break
        round_id = job.get('round_id')
        challenge_hex = job['challenge_hex']
        target_hex = job['target_hex']
        start_nonce = job['start_nonce']
        batch_size = job['batch_size']
        threads = job['threads']
        t0 = time.time()
        nonce_hex, hash_hex = miner.mine(challenge_hex, target_hex, start_nonce, batch_size=batch_size, threads_per_block=threads)
        elapsed = max(time.time() - t0, 1e-9)
        res_q.put({
            'type': 'result',
            'round_id': round_id,
            'gpu_id': gpu_id,
            'start_nonce': start_nonce,
            'elapsed': elapsed,
            'hashrate': batch_size / elapsed,
            'hashes': batch_size,
            'nonce_hex': nonce_hex,
            'hash_hex': hash_hex,
        })


def render_dashboard(gpu_count, state):
    lines = [
        "HASH256 MULTI-GPU MINER",
        "=" * 64,
        f"Wallet      : {state['wallet']}",
        f"RPC         : {state['rpc']}",
        f"Epoch       : {state['epoch']}",
        f"Blocks Left : {state['blocks_left']}",
        f"Challenge   : 0x{state['challenge'][:16]}...",
        f"Difficulty  : {state['difficulty']}",
        "",
        f"Batch       : {state['batch_num']}",
        f"Per GPU     : {state['batch_size']:,}",
        f"Total Rate  : {state['total_hr']/1e9:.2f} GH/s",
        f"Avg Rate    : {state['avg_hr']/1e9:.2f} GH/s",
        f"Hashes      : {state['total_hashes']:,}",
        f"Solutions   : {state['solutions']}",
        f"Last Event  : {state['last_event']}",
        "",
        "Per GPU",
        "-" * 64,
    ]
    for i in range(gpu_count):
        lines.append(f"GPU{i:<2}        : {state['per_gpu_hr'].get(i, 0.0)/1e9:.2f} GH/s")
    lines.extend(["", "Ctrl+C stop miner"])
    sys.stdout.write("\033[2J\033[H" + "\n".join(lines) + "\n")
    sys.stdout.flush()


def run_multi_gpu(contract, args, pk):
    lib_path = args.cuda_lib
    if lib_path is None:
        lib_path = str((Path(__file__).parent / 'cuda' / 'libhash256miner.so').resolve())
    gpu_count = args.gpu_count or detect_gpu_count()
    gpu_count = max(1, gpu_count)
    print(f"  [MULTI] Starting async single miner on {gpu_count} GPU(s)")

    ctx = mp.get_context('spawn')
    job_qs = []
    workers = []
    res_q = ctx.Queue()
    for gpu_id in range(gpu_count):
        q = ctx.Queue()
        p = ctx.Process(target=worker_loop, args=(gpu_id, lib_path, q, res_q), daemon=True)
        p.start()
        job_qs.append(q)
        workers.append(p)

    hello = 0
    while hello < gpu_count:
        msg = res_q.get()
        if msg.get('type') == 'hello':
            hello += 1

    running = True
    total_hashes = 0
    solutions = 0
    t0 = time.time()
    per_gpu_hr = {i: 0.0 for i in range(gpu_count)}
    state = {
        'wallet': contract.wallet,
        'rpc': contract.w3.provider.endpoint_uri,
        'epoch': '-',
        'blocks_left': '-',
        'challenge': '0',
        'difficulty': '-',
        'batch_num': 0,
        'batch_size': args.batch_size,
        'total_hr': 0.0,
        'avg_hr': 0.0,
        'total_hashes': 0,
        'solutions': 0,
        'per_gpu_hr': per_gpu_hr,
        'last_event': 'starting async workers',
    }

    def stop(sig, frame):
        nonlocal running
        state['last_event'] = 'stopping after in-flight batches'
        render_dashboard(gpu_count, state)
        running = False
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def send_job(gpu_id, round_id, challenge_hex, target_hex, start_nonce):
        job_qs[gpu_id].put({
            'round_id': round_id,
            'challenge_hex': challenge_hex,
            'target_hex': target_hex,
            'start_nonce': start_nonce,
            'batch_size': args.batch_size,
            'threads': args.threads,
        })

    state['last_event'] = 'workers ready; async scheduler active'
    render_dashboard(gpu_count, state)

    while running:
        try:
            challenge_hex = contract.get_challenge()
            difficulty = contract.get_difficulty()
            mining_state = contract.get_mining_state()
            target_hex = contract.difficulty_to_target_hex(difficulty)
            state['epoch'] = mining_state['epoch']
            state['blocks_left'] = mining_state['epochBlocksLeft']
            state['challenge'] = challenge_hex
            state['difficulty'] = difficulty
            state['last_event'] = 'new round active'

            round_id = random.randint(1, 2**31 - 1)
            nonce_cursor = random.randint(0, 2**48)
            completed_batches = 0
            found = False
            render_dashboard(gpu_count, state)

            for gpu_id in range(gpu_count):
                send_job(gpu_id, round_id, challenge_hex, target_hex, nonce_cursor)
                nonce_cursor += args.batch_size

            while running and not found:
                r = res_q.get()
                if r.get('type') != 'result':
                    continue
                if r.get('round_id') != round_id:
                    continue

                gpu_id = r['gpu_id']
                per_gpu_hr[gpu_id] = r['hashrate']
                total_hashes += r['hashes']
                completed_batches += 1

                total_hr = sum(per_gpu_hr.values())
                avg_hr = total_hashes / max(time.time() - t0, 1e-9)
                state['batch_num'] = completed_batches
                state['total_hr'] = total_hr
                state['avg_hr'] = avg_hr
                state['total_hashes'] = total_hashes
                state['solutions'] = solutions
                state['last_event'] = f'hashing; last done GPU{gpu_id}'
                render_dashboard(gpu_count, state)

                if r['nonce_hex']:
                    found = True
                    solutions += 1
                    nonce_int = int(r['nonce_hex'], 16)
                    state['solutions'] = solutions
                    state['last_event'] = f"solution found on GPU{gpu_id} nonce={nonce_int}"
                    render_dashboard(gpu_count, state)
                    try:
                        success = contract.submit_solution(
                            nonce_int,
                            expected_challenge=challenge_hex,
                            gas_price_gwei=args.gas_price,
                            gas_limit=args.gas_limit,
                            priority_fee_gwei=args.priority_fee,
                        )
                        state['last_event'] = 'tx confirmed' if success else 'tx failed or lost race'
                    except Exception as e:
                        state['last_event'] = f'submit skipped/failed: {e}'
                    render_dashboard(gpu_count, state)
                    break

                if completed_batches % args.epoch_check_batches == 0:
                    new_challenge = contract.get_challenge()
                    if new_challenge != challenge_hex:
                        state['last_event'] = 'challenge changed; flushing in-flight work'
                        render_dashboard(gpu_count, state)
                        break

                send_job(gpu_id, round_id, challenge_hex, target_hex, nonce_cursor)
                nonce_cursor += args.batch_size

            if running and not found:
                # Drain any in-flight results from old challenge before starting next round.
                drain_until = time.time() + 2.0
                while time.time() < drain_until:
                    try:
                        res_q.get_nowait()
                    except Exception:
                        break
                time.sleep(0.1)
        except KeyboardInterrupt:
            break
        except Exception as e:
            state['last_event'] = f'error: {e} | retry in 5s'
            render_dashboard(gpu_count, state)
            time.sleep(5)

    for q in job_qs:
        q.put(None)
    for p in workers:
        p.join(timeout=1)
        if p.is_alive():
            p.terminate()
    total_time = max(time.time() - t0, 1e-9)
    state['avg_hr'] = total_hashes / total_time
    state['last_event'] = 'stopped'
    render_dashboard(gpu_count, state)
    print(f"\n  Session: {total_time:.0f}s | Hashes: {total_hashes:,}")
    print(f"  Avg: {total_hashes/total_time/1e9:.2f} GH/s | Solutions: {solutions}\n")


def run_single_gpu(contract, args):
    print("  [INIT] Loading miner...")
    if args.cpu:
        miner = CPUMiner()
    else:
        try:
            miner = GPUMiner(lib_path=args.cuda_lib)
            count, info = miner.info()
            print(f"  [GPU] {info} ({count} device(s))")
        except FileNotFoundError as e:
            print(f"  [!] {e}")
            print("  [!] Falling back to CPU...\n")
            miner = CPUMiner()

    running = True
    total_hashes = 0
    solutions = 0
    t0 = time.time()

    def stop(sig, frame):
        nonlocal running
        print("\n\n  [!] Stopping miner...")
        running = False
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    print(f"  [CONFIG] Batch size: {args.batch_size:,}")
    print(f"  [CONFIG] Mode: {'CPU' if args.cpu else 'CUDA GPU'}")
    print(f"  [START] Mining started!\n")

    while running:
        try:
            challenge_hex = contract.get_challenge()
            difficulty = contract.get_difficulty()
            target_hex = contract.difficulty_to_target_hex(difficulty)
            print(f"\n  [MINING] Challenge: 0x{challenge_hex[:16]}...")
            print(f"  [MINING] Difficulty: {difficulty}")
            batch_num = 0
            found = False
            nonce_offset = random.randint(0, 2**48)
            while running and not found:
                t1 = time.time()
                start_nonce = nonce_offset + (batch_num * args.batch_size)
                nonce_hex, hash_hex = miner.mine(challenge_hex, target_hex, start_nonce, batch_size=args.batch_size, threads_per_block=args.threads)
                elapsed = max(time.time() - t1, 1e-9)
                total_hashes += args.batch_size
                hr = args.batch_size / elapsed
                avg_hr = total_hashes / max(time.time() - t0, 1e-9)
                sys.stdout.write(f"\r  [HASH] Batch #{batch_num} | {hr/1e6:.1f} MH/s (avg {avg_hr/1e6:.1f}) | Total: {total_hashes:,} | Solutions: {solutions}")
                sys.stdout.flush()
                if nonce_hex:
                    found = True
                    solutions += 1
                    nonce_int = int(nonce_hex, 16)
                    print(f"\n\n  {'='*55}")
                    print("  SOLUTION FOUND!")
                    print(f"  Nonce: {nonce_int}")
                    print(f"  Hash:  0x{hash_hex}")
                    print(f"  {'='*55}\n")
                    try:
                        success = contract.submit_solution(
                            nonce_int,
                            expected_challenge=challenge_hex,
                            gas_price_gwei=args.gas_price,
                            gas_limit=args.gas_limit,
                            priority_fee_gwei=args.priority_fee,
                        )
                        if success:
                            print("  [OK] Minted HASH tokens!\n")
                        else:
                            print("  [!] TX failed (someone mined first?)\n")
                    except Exception as e:
                        print(f"  [ERROR] Submit failed: {e}\n")
                batch_num += 1
                if batch_num % 20 == 0 and not found:
                    new_challenge = contract.get_challenge()
                    if new_challenge != challenge_hex:
                        print("\n  [!] Challenge changed (new epoch), restarting...")
                        break
            if running and not found:
                time.sleep(1)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n  [ERROR] {e} - retry in 5s")
            time.sleep(5)

    total_time = max(time.time() - t0, 1e-9)
    print(f"\n\n  {'='*55}")
    print(f"  Session: {total_time:.0f}s | Hashes: {total_hashes:,}")
    print(f"  Avg: {total_hashes/total_time/1e6:.1f} MH/s | Solutions: {solutions}")
    print(f"  {'='*55}\n")


def main():
    parser = argparse.ArgumentParser(description="HASH256 GPU Miner - https://hash256.org")
    parser.add_argument("--private-key", "-k", default=os.getenv("PRIVATE_KEY"), help="Private key (or set PRIVATE_KEY env)")
    parser.add_argument("--rpc", "-r", default=os.getenv("RPC_URL", "https://eth.llamarpc.com"), help="Ethereum RPC URL")
    parser.add_argument("--batch-size", "-b", type=int, default=33554432, help="Nonces per GPU batch")
    parser.add_argument("--threads", "-t", type=int, default=256, help="CUDA threads per block")
    parser.add_argument("--gas-price", type=float, default=None, help="Legacy gas price in gwei (default: EIP-1559 auto)")
    parser.add_argument("--priority-fee", type=float, default=float(os.getenv("PRIORITY_FEE_GWEI", "5")), help="EIP-1559 priority fee in gwei (default: 5)")
    parser.add_argument("--gas-limit", type=int, default=300000, help="Fallback gas limit for mine() tx")
    parser.add_argument("--cuda-lib", default=None, help="Path to CUDA library")
    parser.add_argument("--cpu", action="store_true", help="Use CPU fallback (slow)")
    parser.add_argument("--all-gpus", action="store_true", help="Use all detected GPUs in one coordinated miner")
    parser.add_argument("--gpu-count", type=int, default=0, help="Override detected GPU count for --all-gpus")
    parser.add_argument("--epoch-check-batches", type=int, default=int(os.getenv("EPOCH_CHECK_BATCHES", "16")), help="Check challenge again every N completed GPU batches in async mode")
    args = parser.parse_args()

    if not args.private_key:
        parser.error("--private-key required (or set PRIVATE_KEY in .env)")
    pk = args.private_key.strip()
    if not pk.startswith("0x"):
        pk = "0x" + pk

    print("""
    ╔══════════════════════════════════════════════════╗
    ║        HASH256 GPU MINER v3.1.0 MULTI-GPU       ║
    ║        Contract: 0xAC7b...A0cc                  ║
    ║        https://hash256.org                      ║
    ╚══════════════════════════════════════════════════╝
    """)

    print("  [INIT] Connecting to Ethereum...")
    contract = HashContract(args.rpc, pk)
    mining_active = contract.display_info()
    if not mining_active:
        print("  [!] Exiting - mining not active yet.")
        sys.exit(0)

    if args.all_gpus and not args.cpu:
        run_multi_gpu(contract, args, pk)
    else:
        run_single_gpu(contract, args)


if __name__ == "__main__":
    main()
