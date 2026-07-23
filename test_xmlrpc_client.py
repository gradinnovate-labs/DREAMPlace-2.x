#!/usr/bin/env python3
"""Test client for DREAMPlace XML-RPC server."""
import xmlrpc.client
import time

SERVER = "http://localhost:9090"

def main():
    c = xmlrpc.client.ServerProxy(SERVER, allow_none=True)

    print("=== 1. ping ===")
    print(c.ping())

    print("\n=== 2. get_supported_params ===")
    params = c.get_supported_params()
    print(f"{len(params)} params: {list(params.keys())}")

    print("\n=== 3. evaluate (calling placer on adaptec1) ===")
    overrides = {
        "num_bins_x": 64,
        "num_bins_y": 64,
        "stop_overflow": 0.5,
        "target_density": 1.0,
    }
    print(f"overrides: {overrides}")
    t0 = time.time()
    result = c.evaluate(
        "smoke_test_1",
        "test/ispd2005/adaptec1.json",
        overrides,
        False,
        600,
    )
    dt = time.time() - t0
    print(f"\nevaluate returned in {dt:.1f}s")
    print(f"success      : {result.get('success')}")
    print(f"final_hpwl   : {result.get('final_hpwl')}")
    print(f"final_iter   : {result.get('final_iteration')}")
    print(f"exec_time    : {result.get('execution_time')}")
    if not result.get('success'):
        print(f"error        : {result.get('error_message', '')[:800]}")

if __name__ == "__main__":
    main()
