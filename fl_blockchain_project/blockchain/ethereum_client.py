"""
Ethereum Blockchain Client cho hệ thống Federated Learning.
Kết nối với Ganache (local) hoặc Ethereum testnet (Sepolia) qua Web3.py.
Tương tác với Smart Contract ModelRegistry.sol để xác thực model updates on-chain.
"""
import json
import os
import time
from typing import Optional, Dict, Any, Tuple, List

from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

from config import get_logger, GANACHE_URL, CONTRACT_ABI_PATH, CONTRACT_ADDRESS_FILE

logger = get_logger("EthereumClient")


class EthereumClient:
    """
    Client kết nối Ethereum blockchain (Ganache hoặc testnet).
    Thay thế SimpleBlockchain bằng on-chain verification thực.
    """
    
    def __init__(self, provider_url: str = None, private_key: str = None, 
                 contract_address: str = None):
        """
        Args:
            provider_url: URL của Ethereum node (Ganache: http://127.0.0.1:7545)
            private_key: Private key để ký transactions
            contract_address: Địa chỉ của deployed ModelRegistry contract
        """
        self.provider_url = provider_url or GANACHE_URL
        self.w3 = Web3(Web3.HTTPProvider(self.provider_url))
        
        # Thêm middleware cho PoA chains (Ganache, testnets)
        self.w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
        
        if not self.w3.is_connected():
            raise ConnectionError(
                f"Không thể kết nối tới Ethereum node tại {self.provider_url}. "
                f"Hãy đảm bảo Ganache đang chạy!"
            )
        logger.info(f"Đã kết nối Ethereum node: {self.provider_url} "
                    f"(Chain ID: {self.w3.eth.chain_id})")
        
        # Thiết lập account
        if private_key:
            self.account = self.w3.eth.account.from_key(private_key)
        else:
            # Dùng account đầu tiên của Ganache nếu không cung cấp private key
            self.account = None
            accounts = self.w3.eth.accounts
            if accounts:
                self.default_address = accounts[0]
                logger.info(f"Sử dụng Ganache account: {self.default_address}")
            else:
                raise RuntimeError("Không tìm thấy account nào trên node!")
        
        # Load contract
        self.contract = None
        self.contract_address = contract_address
        if contract_address:
            self._load_contract(contract_address)
        elif os.path.exists(CONTRACT_ADDRESS_FILE):
            self._load_contract_from_file()
    
    def _load_contract(self, address: str):
        """Load contract từ ABI file và địa chỉ."""
        if not os.path.exists(CONTRACT_ABI_PATH):
            logger.warning(f"ABI file không tồn tại: {CONTRACT_ABI_PATH}")
            return
        
        with open(CONTRACT_ABI_PATH, 'r') as f:
            contract_data = json.load(f)
        
        abi = contract_data.get('abi', contract_data)
        self.contract_address = address
        self.contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(address),
            abi=abi
        )
        logger.info(f"Loaded contract: {address}")
    
    def _load_contract_from_file(self):
        """Load contract address từ file đã deploy."""
        try:
            with open(CONTRACT_ADDRESS_FILE, 'r') as f:
                data = json.load(f)
            address = data.get('contract_address')
            if address:
                self._load_contract(address)
        except Exception as e:
            logger.warning(f"Không thể load contract từ file: {e}")
    
    def _get_sender_address(self) -> str:
        """Lấy địa chỉ gửi transaction."""
        if self.account:
            return self.account.address
        return self.default_address
    
    def _send_transaction(self, tx_function) -> Dict[str, Any]:
        """
        Build, sign và gửi transaction lên blockchain.
        
        Args:
            tx_function: Contract function đã được gọi (e.g., contract.functions.submitUpdate(...))
        
        Returns:
            Transaction receipt
        """
        sender = self._get_sender_address()
        nonce = self.w3.eth.get_transaction_count(sender)
        
        tx = tx_function.build_transaction({
            'from': sender,
            'nonce': nonce,
            'gas': 3000000,
            'gasPrice': self.w3.eth.gas_price,
        })
        
        if self.account:
            # Ký bằng private key (production mode)
            signed = self.w3.eth.account.sign_transaction(tx, self.account.key)
            tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        else:
            # Ganache mode — gửi trực tiếp không cần ký
            tx_hash = self.w3.eth.send_transaction(tx)
        
        # Đợi transaction được mine
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
        
        logger.info(f"Transaction mined: block #{receipt['blockNumber']}, "
                    f"gas used: {receipt['gasUsed']}, "
                    f"tx: {receipt['transactionHash'].hex()[:16]}...")
        
        return dict(receipt)
    
    # ==================== Model Update Functions ====================
    
    def register_model_update(self, client_id: str, model_hash: str) -> Dict[str, Any]:
        """
        Ghi hash model update lên blockchain (on-chain transaction).
        
        Args:
            client_id: ID của bệnh viện
            model_hash: SHA-256 hash của model weights
            
        Returns:
            Transaction receipt với block number, gas used, tx hash
        """
        if not self.contract:
            raise RuntimeError("Contract chưa được deploy! Chạy deploy_contract.py trước.")
        
        tx_func = self.contract.functions.submitUpdate(client_id, model_hash)
        receipt = self._send_transaction(tx_func)
        
        # Parse events
        events = self.contract.events.UpdateSubmitted().process_receipt(receipt)
        if events:
            event = events[0]['args']
            logger.info(f"On-chain: {event['clientId']} registered update "
                       f"(round {event['roundNumber']}, index {event['updateIndex']})")
        
        return {
            'status': 'success',
            'block_number': receipt['blockNumber'],
            'gas_used': receipt['gasUsed'],
            'tx_hash': receipt['transactionHash'].hex(),
        }
    
    def verify_model_update(self, client_id: str, model_hash: str) -> bool:
        """
        Xác thực model update on-chain (view function — miễn phí, không tốn gas).
        
        Returns:
            True nếu hash tồn tại trên blockchain
        """
        if not self.contract:
            logger.warning("Contract chưa được load — trả về False")
            return False
        
        exists, index = self.contract.functions.verifyUpdate(client_id, model_hash).call()
        
        if exists:
            logger.info(f"On-chain verification: {client_id} ✓ (index={index})")
        else:
            logger.warning(f"On-chain verification: {client_id} ✗ — hash không tồn tại!")
        
        return exists
    
    def mark_update_verified(self, update_index: int) -> Dict[str, Any]:
        """Đánh dấu update đã được server xác thực."""
        if not self.contract:
            raise RuntimeError("Contract chưa được deploy!")
        
        tx_func = self.contract.functions.markVerified(update_index)
        return self._send_transaction(tx_func)

    def mark_update_verified_by_hash(self, client_id: str, model_hash: str) -> bool:
        """
        Đánh dấu update là verified nếu tìm thấy index tương ứng.
        Hàm này dùng cho robust aggregation gate phía server.
        """
        if not self.contract:
            return False
        exists, index = self.contract.functions.verifyUpdate(client_id, model_hash).call()
        if not exists:
            return False
        self.mark_update_verified(int(index))
        return True
    
    # ==================== Round Management ====================
    
    def complete_round(self) -> Dict[str, Any]:
        """Hoàn thành round và bắt đầu round mới on-chain."""
        if not self.contract:
            raise RuntimeError("Contract chưa được deploy!")
        
        tx_func = self.contract.functions.completeRound()
        receipt = self._send_transaction(tx_func)
        
        events = self.contract.events.RoundCompleted().process_receipt(receipt)
        if events:
            event = events[0]['args']
            logger.info(f"Round {event['roundNumber']} completed on-chain "
                       f"({event['numUpdates']} updates)")
        
        return {
            'status': 'success',
            'block_number': receipt['blockNumber'],
            'tx_hash': receipt['transactionHash'].hex(),
        }
    
    def register_client(self, client_id: str, client_address: str = None) -> Dict[str, Any]:
        """Đăng ký client mới on-chain."""
        if not self.contract:
            raise RuntimeError("Contract chưa được deploy!")
        
        if not client_address:
            # Gán một Ganache account cho client
            accounts = self.w3.eth.accounts
            client_address = accounts[min(len(accounts) - 1, 1)]
        
        tx_func = self.contract.functions.registerClient(
            client_id, Web3.to_checksum_address(client_address)
        )
        return self._send_transaction(tx_func)
    
    # ==================== Query Functions (View — Free) ====================
    
    def get_update_count(self) -> int:
        """Số lượng model updates trên blockchain."""
        if not self.contract:
            return 0
        return self.contract.functions.getUpdateCount().call()
    
    def get_update(self, index: int) -> Dict[str, Any]:
        """Lấy thông tin một model update."""
        if not self.contract:
            return {}
        
        result = self.contract.functions.getUpdate(index).call()
        return {
            'client_address': result[0],
            'client_id': result[1],
            'model_hash': result[2],
            'timestamp': result[3],
            'round_number': result[4],
            'verified': result[5],
        }
    
    def get_current_round(self) -> int:
        """Round hiện tại."""
        if not self.contract:
            return 0
        return self.contract.functions.currentRound().call()
    
    def get_round_info(self, round_number: int) -> Dict[str, Any]:
        """Thông tin của một round."""
        if not self.contract:
            return {}
        
        result = self.contract.functions.getRoundInfo(round_number).call()
        return {
            'start_time': result[0],
            'end_time': result[1],
            'num_updates': result[2],
            'aggregated': result[3],
        }
    
    def get_all_updates(self) -> List[Dict[str, Any]]:
        """Lấy toàn bộ lịch sử updates."""
        count = self.get_update_count()
        return [self.get_update(i) for i in range(count)]
    
    # ==================== Chain Info ====================
    
    def get_chain_info(self) -> Dict[str, Any]:
        """Thông tin blockchain hiện tại."""
        return {
            'connected': self.w3.is_connected(),
            'chain_id': self.w3.eth.chain_id,
            'block_number': self.w3.eth.block_number,
            'gas_price': self.w3.eth.gas_price,
            'contract_address': self.contract_address,
            'current_round': self.get_current_round() if self.contract else 0,
            'total_updates': self.get_update_count(),
            'provider': self.provider_url,
        }
    
    def get_block(self, block_number: int) -> Dict[str, Any]:
        """Lấy thông tin một block."""
        block = self.w3.eth.get_block(block_number, full_transactions=True)
        return dict(block)
    
    def get_transaction(self, tx_hash: str) -> Dict[str, Any]:
        """Lấy thông tin một transaction."""
        tx = self.w3.eth.get_transaction(tx_hash)
        return dict(tx)
