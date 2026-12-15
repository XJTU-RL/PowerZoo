function r5_sources(name)
% Replace the six constant P/Q inputs by zero-order holds in a private copy.
    for k=1:6
        ids=[3581,3583,3684,3685,3689,3690];
        h=Simulink.ID.getHandle(sprintf('%s:%d',name,ids(k)));
        path=getfullname(h);
        port=get_param(h,'PortHandles');
        pos=get_param(h,'Position');
        line=get_param(port.Outport,'Line');
        dst=get_param(line,'DstPortHandle');
        assert(isscalar(dst));
        delete_line(line);
        delete_block(h);
        new=add_block('simulink/Sources/From Workspace',path,'Position',pos);
        set_param(new,'VariableName',sprintf('r5pq%d',k),'Interpolate','off', ...
            'SampleTime','0.02','OutputAfterFinalValue','Holding final value');
        ports=get_param(new,'PortHandles');
        add_line(name,ports.Outport,dst,'autorouting','on');
    end
end
