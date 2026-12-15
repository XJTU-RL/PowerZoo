function r52_sample_times(name)
% Run in the model start callback, while compiled sample times are available.
    ids=[3201 3269 3343 3184 3252 3326 3192 3260 3334 ...
        3443 3444 3445 3464 3465 3466 3485 3486 3487 ...
        3438 3459 3480 3439 3460 3481 3575 3596 1943 3579];
    for id=ids
        h=Simulink.ID.getHandle(sprintf('%s:%d',name,id));
        field=sprintf('sid%d',id);
        clocks.(field).path=getfullname(h);
        clocks.(field).period_offset=get_param(h,'CompiledSampleTime');
    end
    for port={'load1p','load1q','loadbus6p','loadbus6q','loadbus5p1','loadbus5q1'}
        clocks.(port{1})=get_param([name '/' port{1}],'CompiledSampleTime');
    end
    assignin('base','r52_compiled',clocks);
end
