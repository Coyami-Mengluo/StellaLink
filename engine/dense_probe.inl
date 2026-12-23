// Android CLI only. Exercise the production shaders, offsets, weight uploads
// and partial tiles, using integer-valued activations to separate ordering
// errors from ordinary activation rounding. Reference uses unpack + FP32.
void Graph::validate() {
    Math ref(4,true);
    int checked=0;
    double maximum=0;
    auto send=[&](const Bank &b,U src,const void *input,size_t bytes) {
        check(bytes<=io.size,"validation input too large");
        std::memcpy(io.memory.ptr,input,bytes);
        auto cmd=ctx.begin();
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&b.set,0,nullptr);
        VkBufferCopy copy{0,4ull*src,bytes};
        vkCmdCopyBuffer(cmd,io.handle,scratch.handle,1,&copy);
        sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
        return cmd;
    };
    auto dispatch=[&](VkCommandBuffer cmd,Operation op,Params p,U gx,U gy,U type,U tile) {
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,program(op,type,tile));
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,gx,gy,1);
    };
    auto compare=[&](VkCommandBuffer cmd,U dst,const Floats &expected) {
        const size_t bytes=expected.size()*4;
        check(bytes<=io.size,"validation output too large");
        sync(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy copy{4ull*dst,0,bytes};
        vkCmdCopyBuffer(cmd,scratch.handle,io.handle,1,&copy);
        sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        finish(cmd);
        auto result=static_cast<const float*>(io.memory.ptr);
        double norm=0,diff=0;
        for(size_t i=0;i<expected.size();i++) {
            double d=expected[i]-result[i];
            diff+=d*d;norm+=double(expected[i])*expected[i];
        }
        double error=std::sqrt(diff/std::max(1e-30,norm));
        check(error<1e-5,"GPU projection validation error "+std::to_string(error));
        maximum=std::max(maximum,error);
        checked++;
    };
    U ids[]={0,0,1,U(w.vocabSize/2),U(w.vocabSize-2),U(w.vocabSize-1)};
    U rows=std::min(5u,maxBatch);
    Floats embedded(rows*w.dim);
    for(U i=0;i<rows;i++) unpack(w.embed,ids[i+1],embedded.data()+i*w.dim);
    auto cmd=send(shared,0,ids,sizeof(ids));
    for(auto &page:embedding) {
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&page.bank.set,0,nullptr);
        dispatch(cmd,Embed,{.dst=x,.base=page.bank.at(page.view),.cols=U(w.dim),.rows=U(page.view.rows),
                     .stride=U(w.embed.stride),.aux=page.start},(w.dim+255)/256,rows,format(w.embed),1);
    }
    compare(cmd,x,embedded);
    auto test=[&](const Tensor &t,const Bank &bank,U rawOffset=0) {
        const U cols=t.cols,r=std::min({U(t.rows),U(w.dim),257u});
        const U src=rawOffset || cols==U(w.dim)?x:cols==U(w.hidden)?gate:cols==U(w.qDim())?q:stateOut;
        check((rawOffset && cols<=U(w.dim)) || cols==U(w.dim) || cols==U(w.hidden) ||
              cols==U(w.qDim()) || (w.interval && cols==U(w.inner())),"validation dimension");
        for(U n:{1u,5u,13u}) {
            if(n>maxBatch) continue;
            Floats input(n*cols),expected(n*r);
            for(size_t i=0;i<input.size();i++)
                input[i]=((i/32)%41==0)?0.f:(i%32==0?127.f:float(int((i*73+41)%255)-127));
            U first=(n==1?0:n==5?(t.rows-r)/2:t.rows-r);
            Tensor part=t;
            part.data+=first*t.stride;part.rows=r;
            ref.linear(part,input.data(),expected.data(),n);
            if(!rawOffset) w.file.dropPages(part.data,part.bytes());
            auto c=send(bank,src,input.data(),input.size()*4);
            dispatch(c,Quant,{.src=src,.dst=packed,.cols=cols},(cols+127)/128,n,8,1);
            sync(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
            U tile=n==1?1:n==5?4:8;
            dispatch(c,Linear,{.src=packed,.dst=y,.base=(rawOffset?rawOffset:bank.at(t))+U(first*t.stride),.cols=cols,
                     .rows=r,.stride=U(t.stride),.batch=n},(r+3)/4,(n+tile-1)/tile,rawOffset?t.type:format(t),tile);
            compare(c,y,expected);
        }
    };
    for(int i:{0,w.layers/2,w.layers-1}) {
        auto &b=w.blocks[i];
        if(b.kvIndex<0) {
            const auto &a=b.linear;
            for(auto t:{&a.qkv,&a.z,&a.alpha,&a.beta,&a.out}) test(*t,layers[i]);
        } else {
            for(auto t:{&b.q,&b.k,&b.v,&b.out}) test(*t,layers[i]);
        }
        for(auto t:{&b.gate,&b.up,&b.down}) test(*t,layers[i]);
    }
    for(auto &page:outputPages()) test(page.view,page.bank);
    if(std::getenv("STELLA_GPU_FORMATS")) {
        check(w.dim>=samples::cols,"validation requires width >=512");
        int count=0;
        const U offset=U(shared.storage.size-65536);
        for(const auto &info:formats) {
            if(!info.fast) continue;
            auto raw=samples::matrix(info);
            Tensor t{raw.data(),info.id,samples::cols,samples::rows,1,rowBytes(info.id,samples::cols)};
            check(denseMatrix(t) && t.bytes()<=65536,"GPU test layout");
            // A private tail on the norm buffer, never on the model file.
            std::memcpy(io.memory.ptr,t.data,t.bytes());
            auto copyCmd=ctx.begin();
            VkBufferCopy transfer{0,offset,t.bytes()};
            vkCmdCopyBuffer(copyCmd,io.handle,shared.storage.handle,1,&transfer);
            sync(copyCmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
            finish(copyCmd);
            try {
                test(t,shared,offset);
                Floats expected(rows*t.cols);
                for(U j=0;j<rows;j++) unpack(t,j,expected.data()+j*t.cols);
                U sampleIds[]={0,0,1,2,3,4};
                auto c=send(shared,0,sampleIds,sizeof(sampleIds));
                dispatch(c,Embed,{.dst=x,.base=offset,.cols=U(t.cols),.rows=U(t.rows),.stride=U(t.stride)},
                         (t.cols+255)/256,rows,t.type,1);
                compare(c,x,expected);
            } catch(const std::exception &e) {throw std::runtime_error(std::string(info.name)+" "+e.what());}
            count++;
        }
        printf("PASS GPU formats=%d\n",count);
    }
    printf("PASS GPU projections=%d max_rel_l2=%.9g\n",checked,maximum);
}
