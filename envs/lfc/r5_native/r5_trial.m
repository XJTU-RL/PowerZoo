function r5_trial(name, commands, out)
    assert(size(commands,2)==7 && all(isfinite(commands),'all'));
    for k=1:6
        assignin('base',sprintf('r5pq%d',k),commands(:,[1,k+1]));
    end
    tic;
    result=sim(name,'ReturnWorkspaceOutputs','on');
    trace=result.get('out_f_load1');
    samples=[trace.Time(:),trace.Data(:)];
    assert(all(isfinite(samples),'all'));
    writematrix(samples,out);
    quiet=samples(samples(:,1)>=20 & samples(:,1)<30,2);
    fprintf('start %.9f, warmup %.9f, span %.9f, min %.9f, end %.9f, N=%d, elapsed %.2fs\n', ...
        samples(1,2),mean(quiet),max(quiet)-min(quiet),min(samples(samples(:,1)>=30,2)),samples(end,2),size(samples,1),toc);
end
