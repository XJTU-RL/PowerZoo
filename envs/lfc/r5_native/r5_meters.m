function report = r5_meters(folder, name, mode)
% Reproduce blank and the last support replay with three independent sensors.
% Run only in a fresh staging directory holding a private SLX copy and R5 helpers.
% Accept either folder/<file> or folder/stage/<file>, without shadowing.
% Default 'pair' replays blank + final. 'all' also replays the 18 MW disturbance
% alone in the same private model, for differential attribution at each port.
% For the independent 18 MW no-support run use a second fresh directory and
% r5_meters(folder,'IEEE9BusSystem',true) after folder/meters/meter_final.csv exists.
    if nargin<3
        mode='pair';
    end
    if nargin<2
        name='IEEE9BusSystem';
    end
    if islogical(mode)
        if mode
            mode='event';
        else
            mode='pair';
        end
    end
    mode=validatestring(mode,{'pair','event','all'});
    assert(~isfile('meter_blank.csv') && ~isfile('meter_final.csv'));
    assert(~isfile('meter_event.csv') && ~isfile('meter_summary.json'));
    last=jsondecode(fileread(evidence(folder,'iteration.json')));
    k=last(end).iteration;
    assert(k==numel(last) && k>=1 && k<=6);
    inputs=readmatrix(evidence(folder,sprintf('support%02d.csv',k)));
    reference=readmatrix(evidence(folder,sprintf('response%02d.csv',k)));
    blank=readmatrix(evidence(folder,'blank.csv'));
    assert(size(inputs,2)==7 && inputs(1,1)==0 && inputs(end,1)==100);
    assert(all(isfinite(inputs),'all') && all(diff(inputs(:,1))>0));
    assert(max(abs(inputs(:,1)*50-round(inputs(:,1)*50)))<1e-6);
    load_system(name);
    assert(strcmp(get_param(name,'FileName'),fullfile(pwd,[name '.slx'])));
    info=r5_setup(name);
    sid=@(id) Simulink.ID.getHandle(sprintf('%s:%d',name,id));
    bus5=get_param(sid(1891),'PortHandles');
    load5=get_param(sid(3686),'PortHandles');
    wire=get_param(bus5.RConn(2),'Line');
    assert(wire==get_param(load5.LConn(1),'Line'));
    sensor5=add_block(getfullname(sid(3652)),[name '/LFC37 branch meter'],'Position',[2600 680 2640 730]);
    ph=get_param(sensor5,'PortHandles');
    delete_line(wire);
    add_line(name,bus5.RConn(2),ph.LConn(1),'autorouting','on');
    add_line(name,ph.RConn(1),load5.LConn(1),'autorouting','on');
    assert(get_param(bus5.RConn(2),'Line')==get_param(ph.LConn(1),'Line'));
    assert(get_param(load5.LConn(1),'Line')==get_param(ph.RConn(1),'Line'));
    sensors=[sid(3652) sid(3647) sensor5];
    assert(all(arrayfun(@(h) str2double(get_param(h,'f0'))==50,sensors)));
    r5_sources(name);
    set_param(sid(3198),'Value','80.88696/247.5');
    set_param(name,'FastRestart','on');
    report=struct('iteration',k,'converged',last(end).converged,'config',info, ...
        'columns','time_s,bus8_hz,p8_W,q8_var,p6_W,q6_var,p5_W,q5_var');
    if ~strcmp(mode,'event')
        alone=[inputs(1,:);100 inputs(1,2:7)];
        [report.blank,base]=recheck(name,sensors,alone,blank,'meter_blank.csv');
        [report.final,withSupport]=recheck(name,sensors,inputs,reference,'meter_final.csv');
        report.blank_adjusted_max_abs=max(abs((withSupport(:,3:end)-base(:,3:end)) - ...
            (held(inputs,withSupport(:,1))-held(alone,base(:,1)))),[],1);
    else
        withSupport=readmatrix(fullfile(folder,'meters','meter_final.csv'));
    end
    if ~strcmp(mode,'pair')
        pulse=repmat(inputs(1,:),4,1);
        pulse(:,1)=[0;30;60;100];
        pulse(2,4)=pulse(2,4)+18e6;
        assert(max(abs(held(inputs,30)-pulse(2,2:end)))<1e-6,'Expected separate 18 MW Bus6 step');
        refEvent=readmatrix(evidence(folder,'step18.csv'));
        assert(size(withSupport,2)==8 && max(abs(withSupport(:,2)-reference(:,2)))<1e-7);
        [report.event,without]=recheck(name,sensors,pulse,refEvent,'meter_event.csv');
        t=without(:,1);
        assert(max(abs(t-withSupport(:,1)))<1e-7);
        actual=without(:,3:end)-withSupport(:,3:end);
        requested=held(pulse,t)-held(inputs,t);
        report.pre_event_max_abs=max(abs(actual(t<30,:)),[],1);
        report.increment_max_abs=max(abs(actual-requested),[],1);
        active=(t>=30 & t<60);
        report.mean_actual_support=mean(actual(active,:),1);
        report.mean_requested_support=mean(requested(active,:),1);
    end
    set_param(name,'FastRestart','off');
    close_system(name,0);
    f=fopen('meter_summary.json','w');
    assert(f>=0);
    guard=onCleanup(@() fclose(f)); %#ok<NASGU>
    fprintf(f,'%s\n',jsonencode(report,'PrettyPrint',true));
end

function path=evidence(folder,file)
    candidates={fullfile(folder,file),fullfile(folder,'stage',file)};
    present=cellfun(@isfile,candidates);
    assert(nnz(present)==1,'Missing or ambiguous evidence file: %s',file);
    path=candidates{present};
end

function pq=held(data,t)
    pq=interp1(round(data(:,1)*50),data(:,2:end),round(t*50),'previous');
end

function [metrics,m]=recheck(name,sensors,data,ref,file)
    for k=1:6
        assignin('base',sprintf('r5pq%d',k),data(:,[1,k+1]));
    end
    result=sim(name,'ReturnWorkspaceOutputs','on');
    assignin('base','last_meter_result',result);
    trace=result.get('out_f_load1');
    m=[trace.Time(:),trace.Data(:)];
    t=m(:,1);
    assert(numel(t)==5001 && max(abs(t-(0:.02:100)'))<1e-7);
    assert(isequal(size(m),size(ref)) && max(abs(t-ref(:,1)))<1e-7);
    warm=m(t>=20 & t<30,2);
    assert(max(abs(warm-50))<=.005 && max(warm)-min(warm)<=.001);
    log=result.get('simlog_IEEE9BusSystem');
    for h=sensors
        node=simscape.logging.findNode(log,getfullname(h));
        p=get(node,'Pm'); q=get(node,'Qm');
        tp=time(p.series); tq=time(q.series);
        assert(numel(tp)==numel(t) && numel(tq)==numel(t));
        assert(max(abs(tp(:)-t))<1e-7 && max(abs(tq(:)-t))<1e-7);
        pw=values(p.series,'W'); qvar=values(q.series,'V*A');
        m=[m pw(:) qvar(:)]; %#ok<AGROW>
    end
    assert(size(m,2)==8 && all(isfinite(m),'all'));
    writematrix(m,file);
    metrics.max_frequency_error_hz=max(abs(m(:,2)-ref(:,2)));
    metrics.warm_mean_hz=mean(warm);
    metrics.warm_span_hz=max(warm)-min(warm);
    target=held(data,t);
    err=m(:,3:end)-target;
    changes=[true;any(abs(diff(target))>1e-6,2)];
    age=t-cummax(t.*changes);
    masks={t>=20 & t<30, t>=30 & age<.2-1e-8, t>=30 & age>=.2-1e-8};
    keys={'warm','transition','held'};
    for k=1:3
        selected=masks{k};
        s=struct('count',sum(selected));
        if s.count>0
            s.mean_error=mean(err(selected,:),1);
            s.max_abs_error=max(abs(err(selected,:)),[],1);
        end
        metrics.(keys{k})=s;
    end
    fprintf('Recorded %s, max frequency delta %.12g Hz\n',file,metrics.max_frequency_error_hz);
end
