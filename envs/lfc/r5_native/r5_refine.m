function report = r5_refine(folder)
% Numerical sensitivity only. Keep the 20 ms output and the physical input
% times unchanged. Run from a separate staging directory with the same SLX.
    name='IEEE9BusSystem';
    last=jsondecode(fileread(fullfile(folder,'iteration.json')));
    assert(last(end).converged && last(end).iteration==numel(last));
    k=last(end).iteration;
    data=readmatrix(fullfile(folder,sprintf('support%02d.csv',k)));
    assert(data(1,1)==0 && data(end,1)==100 && size(data,2)==7);
    assert(all(diff(data(:,1))>0) && all(isfinite(data),'all'));
    load_system(name);
    guard=onCleanup(@() close_system(name,0)); %#ok<NASGU>
    assert(strcmp(get_param(name,'FileName'),fullfile(pwd,[name '.slx'])));
    r5_setup(name);
    r5_sources(name);
    set_param(Simulink.ID.getHandle([name ':3198']),'Value','80.88696/247.5');
    solver=Simulink.ID.getHandle([name ':1943']);
    assert(strcmp(get_param(solver,'UseLocalSolver'),'on'));
    % Refine internal phasor/physical and governor clocks in sync. The
    % measurement output and held PCC inputs remain on their original grid.
    assignin('base','Ts',.01);
    set_param(solver,'LocalSolverSampleTime','Ts');
    set_param(name,'FixedStep','Ts','EnableMultiTasking','off');
    assert(strcmp(get_param(solver,'LocalSolverSampleTime'),'Ts'));
    assert(str2double(get_param(Simulink.ID.getHandle([name ':3596']),'SampleTime'))==.02);
    set_param(name,'FastRestart','on');
    fprintf('global step %s, Simscape step %s, controller Ts %.5f\n', ...
        get_param(name,'FixedStep'),get_param(solver,'LocalSolverSampleTime'),evalin('base','Ts'));
    initial=data(1,:);
    pulse=repmat(initial,4,1);
    pulse(:,1)=[0;30;60;100];
    pulse(2,4)=pulse(2,4)+18e6;
    cases={pulse([1,4],:),pulse,data};
    files={'blank','step18',sprintf('response%02d',k)};
    for j=1:3
        target=[files{j} '_10ms.csv'];
        assert(~isfile(target));
        r5_trial(name,cases{j},target);
        fine=readmatrix(target);
        coarse=readmatrix(fullfile(folder,[files{j} '.csv']));
        assert(isequal(size(fine),[5001 2]) && max(abs(coarse(:,1)-fine(:,1)))<1e-7);
        warm=fine(fine(:,1)>=20 & fine(:,1)<30,2);
        assert(max(abs(warm-50))<=.005 && max(warm)-min(warm)<=.001);
        event=fine(:,1)>=30 & fine(:,1)<60;
        report(j).max_delta_hz=max(abs(fine(event,2)-coarse(event,2))); %#ok<AGROW>
        report(j).nadir_hz=min(fine(event,2)); %#ok<AGROW>
    end
    set_param(name,'FastRestart','off');
    fprintf('REFINED: %.12g Hz improvement\n',report(3).nadir_hz-report(2).nadir_hz);
end
