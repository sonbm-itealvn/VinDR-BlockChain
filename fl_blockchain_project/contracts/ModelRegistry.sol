// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title ModelRegistry
 * @dev Smart contract quản lý các bản cập nhật mô hình trong hệ thống Federated Learning.
 * 
 * Chức năng:
 * - Lưu trữ hash SHA-256 của model weights on-chain (không lưu trọng số thực)
 * - Xác thực tính toàn vẹn của model updates
 * - Theo dõi lịch sử training rounds
 * - Quản lý danh sách client được phép tham gia
 */
contract ModelRegistry {
    
    // ==================== Structs ====================
    struct ModelUpdate {
        address clientAddress;      // Địa chỉ Ethereum của client
        string clientId;            // ID bệnh viện (e.g., "Hospital_A")
        string modelHash;           // SHA-256 hash của model weights
        uint256 timestamp;          // Thời gian ghi nhận
        uint256 roundNumber;        // Vòng huấn luyện FL
        bool verified;              // Đã được server xác thực chưa
    }
    
    struct RoundInfo {
        uint256 roundNumber;
        uint256 startTime;
        uint256 endTime;
        uint256 numUpdates;
        bool aggregated;
    }
    
    // ==================== State Variables ====================
    ModelUpdate[] public updates;
    mapping(uint256 => RoundInfo) public rounds;
    mapping(string => bool) public registeredClients;
    mapping(string => address) public clientAddresses;
    
    uint256 public currentRound;
    uint256 public totalUpdates;
    address public owner;
    
    // ==================== Events ====================
    event ClientRegistered(string clientId, address clientAddress);
    event UpdateSubmitted(string clientId, string modelHash, uint256 roundNumber, uint256 updateIndex);
    event UpdateVerified(uint256 updateIndex, string clientId);
    event RoundStarted(uint256 roundNumber, uint256 timestamp);
    event RoundCompleted(uint256 roundNumber, uint256 timestamp, uint256 numUpdates);
    
    // ==================== Modifiers ====================
    modifier onlyOwner() {
        require(msg.sender == owner, "Only server owner can call this function");
        _;
    }
    
    modifier onlyRegisteredClient(string memory _clientId) {
        require(registeredClients[_clientId], "Client not registered");
        _;
    }
    
    // ==================== Constructor ====================
    constructor() {
        owner = msg.sender;
        currentRound = 0;
        totalUpdates = 0;
        
        // Bắt đầu round 0
        rounds[0] = RoundInfo({
            roundNumber: 0,
            startTime: block.timestamp,
            endTime: 0,
            numUpdates: 0,
            aggregated: false
        });
        
        emit RoundStarted(0, block.timestamp);
    }
    
    // ==================== Client Management ====================
    
    /**
     * @dev Đăng ký client mới (chỉ owner/server được gọi)
     */
    function registerClient(string memory _clientId, address _clientAddress) public onlyOwner {
        require(!registeredClients[_clientId], "Client already registered");
        registeredClients[_clientId] = true;
        clientAddresses[_clientId] = _clientAddress;
        emit ClientRegistered(_clientId, _clientAddress);
    }
    
    // ==================== Model Update Functions ====================
    
    /**
     * @dev Client gửi hash model update lên blockchain
     * @param _clientId ID của bệnh viện
     * @param _modelHash SHA-256 hash của model weights
     */
    function submitUpdate(
        string memory _clientId, 
        string memory _modelHash
    ) public {
        updates.push(ModelUpdate({
            clientAddress: msg.sender,
            clientId: _clientId,
            modelHash: _modelHash,
            timestamp: block.timestamp,
            roundNumber: currentRound,
            verified: false
        }));
        
        totalUpdates++;
        rounds[currentRound].numUpdates++;
        
        emit UpdateSubmitted(_clientId, _modelHash, currentRound, updates.length - 1);
    }
    
    /**
     * @dev Server xác thực một model update
     */
    function markVerified(uint256 _updateIndex) public onlyOwner {
        require(_updateIndex < updates.length, "Invalid update index");
        updates[_updateIndex].verified = true;
        emit UpdateVerified(_updateIndex, updates[_updateIndex].clientId);
    }
    
    /**
     * @dev Kiểm tra xem model update có tồn tại trên blockchain không
     * @return exists True nếu hash tồn tại
     * @return index Vị trí trong mảng updates
     */
    function verifyUpdate(
        string memory _clientId, 
        string memory _modelHash
    ) public view returns (bool exists, uint256 index) {
        for (uint256 i = updates.length; i > 0; i--) {
            ModelUpdate memory u = updates[i - 1];
            if (keccak256(bytes(u.clientId)) == keccak256(bytes(_clientId)) &&
                keccak256(bytes(u.modelHash)) == keccak256(bytes(_modelHash))) {
                return (true, i - 1);
            }
        }
        return (false, 0);
    }
    
    // ==================== Round Management ====================
    
    /**
     * @dev Hoàn thành round hiện tại và bắt đầu round mới (chỉ owner)
     */
    function completeRound() public onlyOwner {
        rounds[currentRound].endTime = block.timestamp;
        rounds[currentRound].aggregated = true;
        
        emit RoundCompleted(currentRound, block.timestamp, rounds[currentRound].numUpdates);
        
        currentRound++;
        rounds[currentRound] = RoundInfo({
            roundNumber: currentRound,
            startTime: block.timestamp,
            endTime: 0,
            numUpdates: 0,
            aggregated: false
        });
        
        emit RoundStarted(currentRound, block.timestamp);
    }
    
    // ==================== View Functions ====================
    
    function getUpdateCount() public view returns (uint256) {
        return updates.length;
    }
    
    function getUpdate(uint256 _index) public view returns (
        address clientAddress,
        string memory clientId,
        string memory modelHash,
        uint256 timestamp,
        uint256 roundNumber,
        bool verified
    ) {
        require(_index < updates.length, "Invalid index");
        ModelUpdate memory u = updates[_index];
        return (u.clientAddress, u.clientId, u.modelHash, u.timestamp, u.roundNumber, u.verified);
    }
    
    function getRoundInfo(uint256 _round) public view returns (
        uint256 startTime,
        uint256 endTime,
        uint256 numUpdates,
        bool aggregated
    ) {
        RoundInfo memory r = rounds[_round];
        return (r.startTime, r.endTime, r.numUpdates, r.aggregated);
    }
    
    function getUpdatesForRound(uint256 _round) public view returns (uint256[] memory) {
        uint256 count = 0;
        for (uint256 i = 0; i < updates.length; i++) {
            if (updates[i].roundNumber == _round) count++;
        }
        
        uint256[] memory indices = new uint256[](count);
        uint256 j = 0;
        for (uint256 i = 0; i < updates.length; i++) {
            if (updates[i].roundNumber == _round) {
                indices[j] = i;
                j++;
            }
        }
        return indices;
    }
    
    function isClientRegistered(string memory _clientId) public view returns (bool) {
        return registeredClients[_clientId];
    }
}
