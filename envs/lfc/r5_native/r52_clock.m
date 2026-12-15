function report=r52_clock(folder,arm,prior)
% Fixed external inputs, 50 Hz working point, 20 ms output. Use a private SLX copy.
% Optional prior points to a completed clock-arm folder. Capture Bus8 on
% the two event cases only, without changing the original measurement.
    capture=nargin==3;
    arm=validatestring(arm,{'S20','E10','E05','G10'});
    name='IEEE9BusSystem';
    idx=jsondecode(fileread(fullfile(folder,'iteration.json')));
    assert(idx(end).converged && idx(end).iteration==4);
    signal=readmatrix(fullfile(folder,'support04.csv'));
    assert(size(signal,2)==7 && signal(1,1)==0 && signal(end,1)==100);
    assert(all(isfinite(signal),'all') && all(diff(signal(:,1))>0));
    assert(max(abs(signal(:,1)*50-round(signal(:,1)*50)))<1e-6);
    assert(~isfile('blank.csv') && ~isfile('step18.csv') && ~isfile('response04.csv'));
    assert(~bdIsLoaded(name),'Run in a fresh session with a private copy');
    load_system(name);
    assert(strcmp(get_param(name,'FileName'),fullfile(pwd,[name '.slx'])));
    cleanup=onCleanup(@() close_private(name)); %#ok<NASGU>
    sid=@(id) Simulink.ID.getHandle(sprintf('%s:%d',name,id));
    info=r5_setup(name);
    r5_sources(name);
    set_param(sid(3198),'Value','80.88696/247.5');
    options=struct('S20',.02,'E10',.01,'E05',.005,'G10',.01);
    dt=options.(arm);
    step=num2str(dt,12);
    set_param(name,'FixedStep',step,'EnableMultiTasking','off');
    solver=sid(1943);
    assert(strcmp(get_param(solver,'UseLocalSolver'),'on'));
    set_param(solver,'LocalSolverSampleTime',step);
    gov=[3170 3238 3312];
    delays=[3201 3269 3343];
    if strcmp(arm,'G10')
        for i=1:3
            set_param(sid(gov(i)),'Ts','0.01');
            set_param(sid(delays(i)),'SampleTime','0.01');
        end
    end
    info.arm=arm;
    info.Ts=evalin('base','Ts');
    info.globalStep=str2double(get_param(name,'FixedStep'));
    info.localStep=str2double(get_param(solver,'LocalSolverSampleTime'));
    info.solver=get_param(solver,'LocalSolverChoice');
    info.multitasking=get_param(name,'EnableMultiTasking');
    info.output=str2double(get_param(sid(3596),'SampleTime'));
    info.powerguiMode=get_param(sid(3579),'SimulationMode');
    assert(info.globalStep==dt && info.localStep==dt);
    assert(info.Ts==.02 && info.output==.02 && strcmp(info.multitasking,'off'));
    info.governorMask=cell(1,3);
    info.governorFeedback=cell(1,3);
    for i=1:3
        info.governorMask{i}=get_param(sid(gov(i)),'Ts');
        info.governorFeedback{i}=get_param(sid(delays(i)),'SampleTime');
    end
    assert(isempty(get_param(name,'StartFcn')));
    set_param(name,'StartFcn',sprintf('r52_sample_times(''%s'');',name));
    first=1;
    if capture
        first=2;
        baseline=readmatrix(fullfile(prior,'blank.csv'));
        assert(isequal(size(baseline),[5001 2]));
        src=get_param(sid(3592),'PortHandles');
        set_param(name,'SignalLogging','on','SignalLoggingName','logsout');
        set_param(src.Outport(1),'DataLogging','on','DataLoggingNameMode','Custom',...
            'DataLoggingName','r52_bus8');
    end
    set_param(name,'FastRestart','on');
    write_json('settings.json',info);
    pulse=repmat(signal(1,:),4,1);
    pulse(:,1)=[0;30;60;100];
    pulse(2,4)=pulse(2,4)+18e6;
    cases={pulse([1 4],:),pulse,signal};
    files={'blank','step18','response04'};
    for j=first:3
        key=files{j};
        dest=[key '.csv'];
        fprintf('R52 %s %s\n',arm,key);
        if capture
            r52_phasor(name,cases{j},key);
            original=readmatrix(fullfile(prior,dest));
            recorded=readmatrix(dest);
            assert(isequal(recorded(:,1),original(:,1)));
            report.(key).difference_hz=max(abs(recorded(:,2)-original(:,2)));
            assert(report.(key).difference_hz<1e-9);
        else
            r5_trial(name,cases{j},dest);
        end
        fine=readmatrix(dest);
        assert(isequal(size(fine),[5001 2]) && max(abs(fine(:,1)-(0:.02:100)'))<1e-7);
        warm=fine(fine(:,1)>=20 & fine(:,1)<30,2);
        assert(max(abs(warm-50))<=.005 && max(warm)-min(warm)<=.001);
        times=evalin('base','r52_compiled');
        write_json([key '_times.json'],times);
        if j==1
            baseline=fine;
        elseif j==2
            event=fine;
        else
            pre=fine(:,1)<signal(3,1)-1e-7;
            assert(max(abs(fine(pre,2)-event(pre,2)))<1e-6);
        end
        pre=fine(:,1)<30-1e-7;
        assert(max(abs(fine(pre,2)-baseline(pre,2)))<1e-6);
        report.(key).warm_mean=mean(warm);
        report.(key).warm_span=max(warm)-min(warm);
        report.(key).nadir_hz=min(fine(fine(:,1)>=30 & fine(:,1)<60,2));
    end
    report.gain_hz=report.response04.nadir_hz-report.step18.nadir_hz;
    write_json('metrics.json',report);
    set_param(name,'FastRestart','off');
    close_system(name,0);
    fprintf('R52 %s complete. Nadir improvement %.10g Hz\n',arm,report.gain_hz);
end

function close_private(name)
    if bdIsLoaded(name)
        set_param(name,'FastRestart','off');
        close_system(name,0);
    end
end

function write_json(file,data)
    assert(~isfile(file));
    id=fopen(file,'w');
    assert(id>=0);
    guard=onCleanup(@() fclose(id)); %#ok<NASGU>
    fprintf(id,'%s\n',jsonencode(data,'PrettyPrint',true));
end
