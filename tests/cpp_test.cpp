#include "resonavi.hpp"
#include <iostream>

int main(){
    try{
        RvtConv1dV1 cfg{1,1,4,1,2,1,0,1,1,0,0};
        auto shape=resonavi::shape(cfg);
        if(shape.y_count!=3)return 1;
        float x[]={1,2,3,4},w[]={2,-1},y[3]{};
        resonavi::conv1d(cfg,{x,w,nullptr,nullptr,y,nullptr,nullptr,nullptr,4,2,0,3});
        if(y[0]!=0||y[1]!=1||y[2]!=2)return 2;
        resonavi::AdamW a({1.f,-1.f});
        a.step({.25f,-.25f});
        auto b=std::move(a);
        uint32_t steps=0;
        auto result=b.weights(&steps);
        if(steps!=1||!(result[0]<1&&result[1]>-1))return 3;
        std::cout<<"C++17 Conv1d and AdamW passed\n";
        return 0;
    }catch(const std::exception& e){
        std::cerr<<e.what()<<"\n";return 4;
    }
}
