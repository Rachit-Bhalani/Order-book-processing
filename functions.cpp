#include "functions.h"
#include <omp.h>
#include <chrono>
#include <set>
#include <fstream>
#include <sstream>
using namespace std;

const int NUM_THREADS = 8;
struct OrderBookEntry {
    uint32_t stockID;
    bool orderType; 
    uint8_t orderQty;
    uint8_t orderValue;
};
struct numberedEntry {
    int entry_id;
    OrderBookEntry entry;
};

struct SnapData {
    uint32_t stockID;
    uint8_t lastSellValue;
    uint8_t lastBuyValue;
};

OrderBookEntry decodePacket(uint64_t packet) {
    OrderBookEntry entry;
    entry.stockID = (packet >> 0) & 0xFFFFFFFF;
    entry.orderType = ((packet >> 32) & 0x1) == 1;
    entry.orderQty = (packet >> 33) & 0xFF;
    entry.orderValue = (packet >> 41) & 0xFF;
    
    return entry;
}


// returns 64 bit result whose lower 49 bits are unstuffed packet
uint64_t unstuffBits(uint64_t packet) {
    uint64_t result = 0;
    int outputBitPos = 0;
    int consecutiveOnes = 0;
    const int TARGET_BITS = 49;
    
    int i = 0;
    while (i < 64 && outputBitPos < TARGET_BITS) {
        bool bit = (packet >> i) & 0x1;
        
        if (bit) {
            consecutiveOnes++;
            result |= (1ULL << outputBitPos);
            outputBitPos++;
            
            if (consecutiveOnes == 5) {
                consecutiveOnes = 0;
                i+=2; 
                continue;
            }
        } else {
            consecutiveOnes = 0;
            outputBitPos++;
        }
        i++;
    }
    
    return result;
}

struct StockInfo {
    uint32_t stockID;
    uint8_t lastSellValue;
    uint8_t lastBuyValue;
    uint8_t minSellValue;
    uint8_t maxBuyValue;
    int64_t sumOrderValue;  
    int orderCount;         
    bool hasSellForMin;     
    bool hasBuyForMax;      
    
    StockInfo() : lastSellValue(0), lastBuyValue(0), 
                  minSellValue(255), maxBuyValue(0),
                  sumOrderValue(0), orderCount(0),
                  hasSellForMin(false), hasBuyForMax(false) {}
    
    int getSpread() const {
        return abs((int)lastSellValue - (int)lastBuyValue);
    }
};

void merge_maps (map<uint32_t, StockInfo>& a, map<uint32_t, StockInfo>& b) {
    for(auto &i : a){
        uint32_t stock_id = i.first;
        auto ptr = b.find(stock_id);
        if(ptr==b.end()) b[stock_id] = i.second;
        else{
            if(i.second.hasSellForMin && !((*ptr).second.hasSellForMin)) {
                (*ptr).second.hasSellForMin = true;
                (*ptr).second.lastSellValue = i.second.lastSellValue;
            }
            if(i.second.hasBuyForMax && !((*ptr).second.hasBuyForMax)) {
                (*ptr).second.hasBuyForMax = true;
                (*ptr).second.lastBuyValue = i.second.lastBuyValue;
            }
        }
    }
    return;
} 

void printSnap (const map<uint32_t, StockInfo>& stockmap, int snapcount){
    std::vector<StockInfo> stocks;
    for (auto& pair : stockmap) {
        stocks.push_back(pair.second);
    }
    
    std::sort(stocks.begin(), stocks.end(), [](const StockInfo& a, const StockInfo& b) {
        int spreadA = a.getSpread();
        int spreadB = b.getSpread();
        if (spreadA != spreadB) {
            return spreadA > spreadB;
        }
        return a.stockID > b.stockID;
    });
    std::string filename = "snap_" + std::to_string(snapcount) + ".txt";
    std::ofstream outFile(filename);
    for (const auto& stock : stocks) {
        int spread = stock.getSpread();
        outFile << stock.stockID << " " 
                << (int)stock.lastSellValue << " " 
                << (int)stock.lastBuyValue << " " 
                << spread << "\n";
    
        }
    outFile.close();
}

int get_last_entry (const vector<numberedEntry>& entries, int snap_count, int freq){
    int low = 0;
    int high = entries.size()-1;
    int ans = -1;
    int target = (snap_count+1)*freq - 1;
    while(low<=high){
        int mid = low + (high-low)/2;
        if(entries[mid].entry_id <= target){
            ans = mid;
            low = mid + 1;
        }
        else{
            high = mid - 1;
        }
    }
    return ans;
}

void updateDisplay1 (const std::vector<uint64_t> &orderBook, int32_t freq) {
    map <uint32_t, vector<numberedEntry>> stockwise_global_sell;
    map <uint32_t, vector<numberedEntry>> stockwise_global_buy;
    #pragma omp parallel 
    {
        map <uint32_t, vector<numberedEntry>> stockwise_local;
        #pragma omp for nowait
        for (int i = 0; i<orderBook.size(); i++){
            uint64_t unstuffed = unstuffBits(orderBook[i]);
            numberedEntry numbered_entry;
            numbered_entry.entry_id = i;
            numbered_entry.entry = decodePacket(unstuffed);
            uint32_t stock_id = numbered_entry.entry.stockID;
            stockwise_local[stock_id].push_back(numbered_entry);
        }

        #pragma omp critical
        {
            for(auto& stock_entries : stockwise_local){
                auto& entries = stock_entries.second;
                int stock_id = stock_entries.first;
                for(auto& entry : entries){
                    if(entry.entry.orderType){
                        stockwise_global_sell[stock_id].push_back(entry);
                    }
                    else{
                        stockwise_global_buy[stock_id].push_back(entry);
                    }
                }
            }
        }     
    }
    // cout<<"Finished building global maps"<<endl;

    int num_snaps = (orderBook.size())/freq + 1;
    set<uint32_t> stock_id_set;
    for(auto& kv : stockwise_global_buy){
        stock_id_set.insert(kv.first);
    }
    for(auto& kv : stockwise_global_sell){
        stock_id_set.insert(kv.first);
    }
    vector<uint32_t> stock_ids(stock_id_set.begin(), stock_id_set.end());
    int num_stocks = stock_ids.size();
    
    // cout<<"Number of stocks: "<<num_stocks<<endl;
    
    // create vector of pointers to stockwise_global_buy and stockwise_global_sell for each stock_id and then sort entries based on entry_id parallely
    vector<vector<numberedEntry>*> stockwise_global_buy_ptrs;
    for(auto& stock : stockwise_global_buy){
        stockwise_global_buy_ptrs.push_back(&stock.second);
    }
    vector<vector<numberedEntry>*> stockwise_global_sell_ptrs;
    for(auto& stock : stockwise_global_sell){
        stockwise_global_sell_ptrs.push_back(&stock.second);
    }
    #pragma omp parallel for schedule(dynamic)
    for(int i = 0; i<stockwise_global_buy_ptrs.size(); i++){
        sort(stockwise_global_buy_ptrs[i]->begin(), stockwise_global_buy_ptrs[i]->end(), [](const numberedEntry& a, const numberedEntry& b){
            return a.entry_id < b.entry_id;
        });
    }
    #pragma omp parallel for schedule(dynamic)
    for(int i = 0; i<stockwise_global_sell_ptrs.size(); i++){
        sort(stockwise_global_sell_ptrs[i]->begin(), stockwise_global_sell_ptrs[i]->end(), [](const numberedEntry& a, const numberedEntry& b){
            return a.entry_id < b.entry_id;
        });
    }

    // cout<<"Finished sorting entries for each stock"<<endl;


    #pragma omp parallel for schedule(dynamic)
    for(int i = 0; i<num_snaps; i++){
        vector<SnapData> snap_data;
        for(int j = 0; j<num_stocks; j++) {
            auto itBuy = stockwise_global_buy.find(stock_ids[j]);
            auto itSell = stockwise_global_sell.find(stock_ids[j]);           
            const vector<numberedEntry>* buyVec = (itBuy == stockwise_global_buy.end() ? nullptr : &itBuy->second);
            const vector<numberedEntry>* sellVec = (itSell == stockwise_global_sell.end() ? nullptr : &itSell->second);
            int last_buy_index = -1;
            int last_sell_index = -1;

            if (buyVec) last_buy_index = get_last_entry(*buyVec, i, freq);
            if (sellVec) last_sell_index = get_last_entry(*sellVec, i, freq);
            if(last_buy_index == -1 && last_sell_index == -1) continue;
            uint8_t last_buy_value = 0;
            uint8_t last_sell_value = 0;
            if(last_buy_index != -1){
                last_buy_value = (*buyVec)[last_buy_index].entry.orderValue;
            }
            if(last_sell_index != -1){
                last_sell_value = (*sellVec)[last_sell_index].entry.orderValue;
            }

            snap_data.push_back({stock_ids[j], last_sell_value,last_buy_value});
        }
        // sort snap_data based on spread and stock_id
        sort (snap_data.begin(), snap_data.end(), [](const SnapData& a, const SnapData& b){
            int spreadA = abs((int)a.lastSellValue - (int)a.lastBuyValue);
            int spreadB = abs((int)b.lastSellValue - (int)b.lastBuyValue);
            if(spreadA != spreadB){
                return spreadA > spreadB;
            }
            return a.stockID > b.stockID;
        });

        std::string filename = "snap_" + std::to_string(i) + ".txt";
        std::ofstream outFile(filename);
        for (const auto& stock : snap_data) {
            int spread = abs((int)stock.lastSellValue - (int)stock.lastBuyValue);
            outFile << stock.stockID << " " 
                    << (int)stock.lastSellValue << " " 
                    << (int)stock.lastBuyValue << " " 
                    << spread << "\n";
        }
        
        outFile.close();
    }
}

void updateDisplay2(const std::vector<uint64_t> &orderBook, int32_t freq) {
    // auto start = chrono::high_resolution_clock::now();
    int32_t n = orderBook.size();
    int32_t num_chunks = (n+freq)/freq;
    vector<map<uint32_t, StockInfo>> stockMap(num_chunks);
    #pragma omp parallel for
    for(int i = 0; i<num_chunks; i++){
        for(int j = i*freq; j<min((i+1)*freq, n); j++){
            uint64_t unstuffed = unstuffBits(orderBook[j]);
            OrderBookEntry entry = decodePacket(unstuffed);

            StockInfo& stock = stockMap[i][entry.stockID];
            stock.stockID = entry.stockID;

            if (entry.orderType) {
                stock.lastSellValue = entry.orderValue;
                stock.hasSellForMin = true;
            } else {
                stock.lastBuyValue = entry.orderValue;
                stock.hasBuyForMax = true;
            }
        }
    }

    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp task
            {
                printSnap(stockMap[0], 0);
            }
            for(int i = 1; i<num_chunks; i++){
                merge_maps(stockMap[i-1], stockMap[i]);
                #pragma omp task firstprivate(i)
                {
                    printSnap(stockMap[i], i);
                }
            }
        }
    }
    // auto end = chrono::high_resolution_clock::now();
    // chrono::duration<double> time_taken = end-start;
    // cout<<"Time taken by updateDisplay parallel"<<" "<<time_taken.count()<<endl;
}

void updateDisplay3(const std::vector<uint64_t> &orderBook, int32_t freq) {
    // auto start = chrono::high_resolution_clock::now();
    std::map<uint32_t, StockInfo> stockMap;
    int snapCount = 0;
    
    for (size_t i = 0; i < orderBook.size(); i++) {
        uint64_t unstuffed = unstuffBits(orderBook[i]);
        OrderBookEntry entry = decodePacket(unstuffed);
        
        StockInfo& stock = stockMap[entry.stockID];
        stock.stockID = entry.stockID;
        
        if (entry.orderType) {
            stock.lastSellValue = entry.orderValue;
            stock.hasSellForMin = true;
            if (entry.orderValue < stock.minSellValue) {
                stock.minSellValue = entry.orderValue;
            }
        } else {
            stock.lastBuyValue = entry.orderValue;
            stock.hasBuyForMax = true;
            if (entry.orderValue > stock.maxBuyValue) {
                stock.maxBuyValue = entry.orderValue;
            }
        }
        
        if ((i + 1) % freq == 0 || i == orderBook.size() - 1) {
            std::vector<StockInfo> stocks;
            for (auto& pair : stockMap) {
                stocks.push_back(pair.second);
            }
            
            std::sort(stocks.begin(), stocks.end(), [](const StockInfo& a, const StockInfo& b) {
                int spreadA = a.getSpread();
                int spreadB = b.getSpread();
                if (spreadA != spreadB) {
                    return spreadA > spreadB;
                }
                return a.stockID > b.stockID;
            });
            
            std::string filename = "snap_correct_" + std::to_string(snapCount) + ".txt";
            std::ofstream outFile(filename);
            
            for (const auto& stock : stocks) {
                int spread = stock.getSpread();
                outFile << stock.stockID << " " 
                        << (int)stock.lastSellValue << " " 
                        << (int)stock.lastBuyValue << " " 
                        << spread << "\n";
            }
            
            outFile.close();
            snapCount++;

            if((orderBook.size()) % freq == 0 && (i + 1) == orderBook.size()) {
                //make a duplicate file
                std::string dupFilename = "snap_correct_" + std::to_string(snapCount) + ".txt";
                std::ofstream dupOutFile(dupFilename);
                for (const auto& stock : stocks) {
                    int spread = stock.getSpread();
                    dupOutFile << stock.stockID << " " 
                            << (int)stock.lastSellValue << " " 
                            << (int)stock.lastBuyValue << " " 
                            << spread << "\n";
                }
                dupOutFile.close();
            }
        }
    }
}

void updateDisplay(const std::vector<uint64_t> &orderBook, int32_t freq) {
    // auto start = chrono::high_resolution_clock::now();
    int num_chunks = (orderBook.size() + freq) / freq;
    if(orderBook.size() < 750) updateDisplay3(orderBook, freq);
    else if(orderBook.size() < 1000 && num_chunks>=50) updateDisplay3(orderBook, freq);
    else if(orderBook.size() >= 1e7 && num_chunks<=20) updateDisplay2(orderBook, freq);
    else updateDisplay1(orderBook, freq);
    // auto end = chrono::high_resolution_clock::now();
    // chrono::duration<double> time_taken = end-start;
    // cout<<"Time taken by UpdateDisplay parallel"<<" "<<time_taken.count()<<endl;
}

int64_t totalAmountTraded (const std::vector<uint64_t> &orderBook) {
    // auto start = chrono::high_resolution_clock::now();
    int64_t total = 0;
    #pragma omp parallel for reduction(+:total)
    for (size_t i = 0; i < orderBook.size(); i++) {
        uint64_t packet = orderBook[i];
        uint64_t unstuffed = unstuffBits(packet);
        OrderBookEntry entry = decodePacket(unstuffed);

        total += (int64_t)entry.orderQty * (int64_t)entry.orderValue;
    }
    // auto end = chrono::high_resolution_clock::now();
    // chrono::duration<double> time_taken = end-start;
    // cout<<"Time taken by totalAmountTraded parallel"<<" "<<time_taken.count()<<endl;
    return total;
}

void merge_map2 (map<uint32_t, StockInfo>& a, map<uint32_t, StockInfo>& b){
    for(auto& i : a){
        int stock_id = i.first;
        auto& stock = i.second;
        auto ptr = b.find(stock_id);
        if(ptr==b.end()) b[stock_id] = stock;
        else {
            (*ptr).second.sumOrderValue+=(stock.sumOrderValue);
            (*ptr).second.orderCount+=(stock.orderCount);
            (*ptr).second.hasBuyForMax = (stock.hasBuyForMax) || (*ptr).second.hasBuyForMax;
            (*ptr).second.hasSellForMin = (stock.hasSellForMin) || (*ptr).second.hasSellForMin;
            (*ptr).second.maxBuyValue = max((*ptr).second.maxBuyValue, stock.maxBuyValue);
            (*ptr).second.minSellValue = min((*ptr).second.minSellValue, stock.minSellValue);
        }
    }
}

void printOrderStats(const std::vector<uint64_t> &orderBook) {
    // auto start = chrono::high_resolution_clock::now();
    map<uint32_t, StockInfo> stockMap_global;
    #pragma omp parallel 
    {
        map<uint32_t, StockInfo> stockMap;

        #pragma omp for nowait
        for (size_t i = 0; i < orderBook.size(); i++) {
            uint64_t unstuffed = unstuffBits(orderBook[i]);
            OrderBookEntry entry = decodePacket(unstuffed);

            StockInfo& stock = stockMap[entry.stockID];
            stock.stockID = entry.stockID;

            if (entry.orderType) {
                stock.hasSellForMin = true;
                if (entry.orderValue < stock.minSellValue) {
                    stock.minSellValue = entry.orderValue;
                }
            } else {
                stock.hasBuyForMax = true;
                if (entry.orderValue > stock.maxBuyValue) {
                    stock.maxBuyValue = entry.orderValue;
                }
            }

            stock.sumOrderValue += (int64_t)entry.orderValue;
            stock.orderCount++;
        }

        #pragma omp critical
        {
            merge_map2(stockMap, stockMap_global);
        }
    } 
    std::ofstream outFile("stats.txt");
    std::ostringstream buffer;
    buffer << std::fixed << std::setprecision(4);

    for (auto& pair : stockMap_global) {
        const StockInfo& stock = pair.second;

        double avgOrderValue = 0.0;
        if (stock.orderCount > 0) {
            avgOrderValue = static_cast<double>(stock.sumOrderValue) /
                            static_cast<double>(stock.orderCount);
        }

        uint8_t minSell = stock.hasSellForMin ? stock.minSellValue : 0;
        uint8_t maxBuy  = stock.hasBuyForMax  ? stock.maxBuyValue  : 0;

        buffer << stock.stockID << " "
               << static_cast<int>(minSell) << " "
               << static_cast<int>(maxBuy) << " "
               << std::fixed << std::setprecision(3)
               << avgOrderValue << "\n";
    }

    // single file write
    outFile << buffer.str();
    outFile.close();

            // auto end = chrono::high_resolution_clock::now();
            // chrono::duration<double> time_taken = end-start;
            // cout<<"Time taken by printOrderStats parallel"<<" "<<time_taken.count()<<endl;
}
