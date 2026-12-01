use strict;
use warnings;
use Test::More;
use_ok('PDL::ML::Engine::LibTorch');
my $obj = PDL::ML::Engine::LibTorch->new;
isa_ok($obj, 'PDL::ML::Engine::LibTorch');
done_testing;
