"""
Script deploy Smart Contract ModelRegistry.sol lên Ganache hoặc Ethereum testnet.

Usage:
    # Deploy lên Ganache (mặc định):
    python blockchain/deploy_contract.py
    
    # Deploy lên Sepolia testnet:
    python blockchain/deploy_contract.py --network sepolia --private-key YOUR_KEY
"""
import json
import os
import sys
import argparse

# Thêm project root vào sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solcx import compile_standard, install_solc
from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

from config import get_logger, GANACHE_URL, CONTRACT_ABI_PATH, CONTRACT_ADDRESS_FILE, SEPOLIA_URL

logger = get_logger("Deploy")

# Cài Solidity compiler
SOLC_VERSION = "0.8.19"


def compile_contract(sol_file: str) -> dict:
    """Compile Solidity contract."""
    logger.info(f"Đang cài Solidity compiler v{SOLC_VERSION}...")
    install_solc(SOLC_VERSION)
    
    with open(sol_file, 'r') as f:
        source_code = f.read()
    
    logger.info("Đang compile smart contract...")
    compiled = compile_standard(
        {
            "language": "Solidity",
            "sources": {
                "ModelRegistry.sol": {"content": source_code}
            },
            "settings": {
                "outputSelection": {
                    "*": {
                        "*": ["abi", "metadata", "evm.bytecode", "evm.sourceMap"]
                    }
                }
            }
        },
        solc_version=SOLC_VERSION
    )
    
    contract_data = compiled["contracts"]["ModelRegistry.sol"]["ModelRegistry"]
    abi = contract_data["abi"]
    bytecode = contract_data["evm"]["bytecode"]["object"]
    
    # Lưu ABI
    os.makedirs(os.path.dirname(CONTRACT_ABI_PATH), exist_ok=True)
    with open(CONTRACT_ABI_PATH, 'w') as f:
        json.dump({"abi": abi}, f, indent=2)
    logger.info(f"ABI đã lưu tại: {CONTRACT_ABI_PATH}")
    
    return {"abi": abi, "bytecode": bytecode}


def deploy_to_network(provider_url: str, private_key: str = None, 
                       contract_data: dict = None) -> str:
    """Deploy contract lên blockchain network."""
    
    w3 = Web3(Web3.HTTPProvider(provider_url))
    w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
    
    if not w3.is_connected():
        raise ConnectionError(f"Không thể kết nối tới {provider_url}. "
                              f"Hãy đảm bảo Ganache hoặc node đang chạy!")
    
    chain_id = w3.eth.chain_id
    logger.info(f"Đã kết nối: {provider_url} (Chain ID: {chain_id})")
    
    # Xác định account deploy
    if private_key:
        account = w3.eth.account.from_key(private_key)
        deployer_address = account.address
    else:
        accounts = w3.eth.accounts
        if not accounts:
            raise RuntimeError("Không tìm thấy account! Cung cấp --private-key")
        deployer_address = accounts[0]
        account = None
    
    balance = w3.eth.get_balance(deployer_address)
    logger.info(f"Deployer: {deployer_address}")
    logger.info(f"Balance: {w3.from_wei(balance, 'ether')} ETH")
    
    # Tạo contract object
    Contract = w3.eth.contract(
        abi=contract_data["abi"],
        bytecode=contract_data["bytecode"]
    )
    
    # Build deploy transaction
    nonce = w3.eth.get_transaction_count(deployer_address)
    tx = Contract.constructor().build_transaction({
        'from': deployer_address,
        'nonce': nonce,
        'gas': 5000000,
        'gasPrice': w3.eth.gas_price,
    })
    
    # Sign & send
    if account:
        signed = w3.eth.account.sign_transaction(tx, account.key)
        tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    else:
        tx_hash = w3.eth.send_transaction(tx)
    
    logger.info(f"Deploy tx sent: {tx_hash.hex()}")
    logger.info("Đang đợi transaction được mine...")
    
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=300)
    contract_address = receipt['contractAddress']
    
    logger.info(f"✅ Contract deployed thành công!")
    logger.info(f"   Address: {contract_address}")
    logger.info(f"   Block: #{receipt['blockNumber']}")
    logger.info(f"   Gas used: {receipt['gasUsed']}")
    logger.info(f"   Tx hash: {receipt['transactionHash'].hex()}")
    
    # Lưu contract address
    deploy_info = {
        'contract_address': contract_address,
        'deployer': deployer_address,
        'network': provider_url,
        'chain_id': chain_id,
        'block_number': receipt['blockNumber'],
        'tx_hash': receipt['transactionHash'].hex(),
    }
    
    with open(CONTRACT_ADDRESS_FILE, 'w') as f:
        json.dump(deploy_info, f, indent=2)
    logger.info(f"Deploy info đã lưu tại: {CONTRACT_ADDRESS_FILE}")
    
    return contract_address


def main():
    parser = argparse.ArgumentParser(description="Deploy ModelRegistry Smart Contract")
    parser.add_argument('--network', choices=['ganache', 'sepolia'], default='ganache',
                        help="Network để deploy (default: ganache)")
    parser.add_argument('--private-key', type=str, default=None,
                        help="Private key cho deployer (bắt buộc cho testnet)")
    parser.add_argument('--ganache-url', type=str, default=GANACHE_URL,
                        help="Ganache RPC URL")
    args = parser.parse_args()
    
    # 1. Compile contract
    sol_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                            "contracts", "ModelRegistry.sol")
    if not os.path.exists(sol_file):
        sol_file = os.path.join(os.path.dirname(__file__), 
                                "..", "contracts", "ModelRegistry.sol")
    
    contract_data = compile_contract(sol_file)
    
    # 2. Deploy
    if args.network == 'ganache':
        provider_url = args.ganache_url
    elif args.network == 'sepolia':
        provider_url = SEPOLIA_URL
        if not args.private_key:
            raise ValueError("Cần --private-key để deploy lên Sepolia!")
    
    contract_address = deploy_to_network(
        provider_url=provider_url,
        private_key=args.private_key,
        contract_data=contract_data
    )
    
    print(f"\n{'='*60}")
    print(f"Contract Address: {contract_address}")
    print(f"{'='*60}")
    print(f"\nBạn có thể bắt đầu chạy FL system:")
    print(f"  python main.py")
    print(f"  python run_simulation.py")


if __name__ == "__main__":
    main()
