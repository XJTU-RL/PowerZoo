function r5_replay(name, folder, blank)
% Optional live session for atomically written, absolute [t P8 Q8 P6 Q6 P5 Q5] inputs (W/var).
% Keep the previously calibrated model alive for at most 15 idle minutes.
    onExit=onCleanup(@() stop_sim(name)); %#ok<NASGU>
    t=(0:0.02:100)';
    warm=t>=20 & t<30;
    validate(t,warm,blank,blank);
    idle=tic;
    for index=1:6
        source=fullfile(folder,sprintf('support%02d.csv',index));
        dest=fullfile(folder,sprintf('response%02d.csv',index));
        while ~isfile(source)
            if toc(idle)>=900 || isfile(fullfile(folder,'stop-replay'))
                return
            end
            pause(1);
        end
        assert(~isfile(dest),'Run already present');
        data=readmatrix(source);
        assert(size(data,2)==7 && all(isfinite(data),'all'));
        assert(data(1,1)==0 && data(end,1)==100 && all(diff(data(:,1))>0));
        assert(max(abs(data(:,1)*50-round(data(:,1)*50)))<1e-6);
        fprintf('Start %s\n',source);
        temp=[dest '.partial.csv'];
        r5_trial(name,data,temp);
        validate(t,warm,readmatrix(temp),blank);
        movefile(temp,dest);
        fprintf('Finished %s\n',dest);
        idle=tic;
    end
end

function validate(t,warm,trace,blank)
    assert(isequal(size(trace),[numel(t),2]) && all(isfinite(trace),'all'));
    assert(max(abs(trace(:,1)-t))<1e-7);
    hz=trace(warm,2);
    assert(max(abs(hz-50))<=.005 && max(hz)-min(hz)<=.001);
    assert(max(abs(hz-blank(warm,2)))<1e-6);
end

function stop_sim(name)
    set_param(name,'FastRestart','off');
    close_system(name,0);
end
