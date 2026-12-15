function r52_phasor(name,commands,key)
% Log the Bus8 PS converter output before the original Frequency (Phasor) block.
    for k=1:6
        assignin('base',sprintf('r5pq%d',k),commands(:,[1,k+1]));
    end
    result=sim(name,'ReturnWorkspaceOutputs','on');
    ref=result.get('out_f_load1');
    writematrix([ref.Time(:) ref.Data(:)],[key '.csv']);
    log=result.get('simlog_IEEE9BusSystem');
    bus=simscape.logging.findNode(log,getfullname(Simulink.ID.getHandle([name ':1890'])));
    logs=result.get('logsout');
    signal=logs.getElement('r52_bus8').Values;
    t=signal.Time(:);
    value=reshape(signal.Data,numel(t),[]);
    assert(all(isfinite(value),'all') && all(diff(t)>0));
    % The single real channel entering Frequency (Phasor) is already a
    % phase angle. Verify it against the native Simscape bus, prior to filtering.
    angles=values(bus.ph.series,'rad');
    nativeTime=time(bus.ph.series);
    assert(isreal(value) && size(value,2)==1 && numel(angles)==numel(t));
    err=max(abs(angles(:)-value));
    assert(err<1e-10 && max(abs(nativeTime(:)-t))<1e-9);
    fprintf('Bus8 phase versus Simscape: %.12g rad\n',err);
    dest=[key '_phasor.csv'];
    assert(~isfile(dest));
    writematrix([t real(value) imag(value)],dest);
    fprintf('%s Bus8: %d samples, %d channels, complex %d, first %g + %gi\n',...
        key,numel(t),size(value,2),~isreal(value),real(value(1)),imag(value(1)));
end
